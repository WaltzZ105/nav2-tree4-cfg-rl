from common import *
import socket,traceback,routing
def group_run(net,ep,folder,greedy=False):
    import torch,model
    from rgb_transport import respond
    from training.cfg import null_messages
    folder.mkdir(parents=True,exist_ok=False)
    store(folder/'episode.json',ep)
    host,client=socket.socketpair()
    host.settimeout(720)
    with host,client:
        child=sp.Popen([os.environ['NAV2_SIM_PYTHON'],'-Bu',str(code/'simulator.py'),str(client.fileno()),str(folder)],pass_fds=(client.fileno(),),env=sim_env())
        client.close()
        try:
            with host.makefile('rwb') as stream:
                for w in weights:
                    branch=folder/('w%.1f'%w)
                    t=0
                    rng_seed=int(sha((ep['id']+str(seed)+str(w)).encode())[:15],16)
                    gen=torch.Generator(device='cuda').manual_seed(rng_seed)
                    @torch.no_grad()
                    def predict(ex):
                        nonlocal t
                        c,feat,z=net.encode(ex)
                        u,_,_=net.encode(dict(images=list(ex['images']),messages=null_messages(len(ex['images']))),z)
                        hc,ac=net.run(c,feat)
                        hu,_=net.run(u,feat)
                        i,j,lp,h,a=model.joint_policy(hc,hu,ac,w,generator=gen,greedy=greedy)
                        kl=(hc.float().softmax(-1)*(hc.float().log_softmax(-1)-hu.float().log_softmax(-1))).sum()
                        assert torch.isfinite(lp) and torch.isfinite(kl)
                        fp=branch/('cache/%03d.pt'%t)
                        ident=None
                        if not greedy:
                            ident=put_tensor(fp,dict(c={k:v.cpu() for k,v in c.items()},u={k:v.cpu() for k,v in u.items()},z=feat.cpu()))
                        ans=dict(w=w,group=ep['id'],tick=t,query=i,class_id=j,chosen=model.CODES[j],logp=float(lp),grid_lp=float(h[i]),cmd_lp=float(a[j]),kl=float(kl),seed=rng_seed,cache_sha=ident,greedy=greedy)
                        t+=4
                        return ans
                    respond(stream,predict)
                    if not (branch/'trace.json').exists():
                        status=child.wait(timeout=60)
                        raise RuntimeError(('missing rollout',ep['id'],w,status))
                    summary=read(branch/'trace.json')['summary']
                    event('trajectory',episode=ep['id'],mode='eval' if greedy else 'train',**summary)
            assert child.wait(timeout=90)==0
        finally:
            if child.poll() is None:child.terminate();child.wait(timeout=20)
    store(folder/'COMPLETE.json',{str(w):digest(folder/('w%.1f'%w)/'trace.json') for w in weights})
def run_slot(plan,i,n,folder,attempt):
    while True:
        if (root/'STOP').exists():raise InterruptedError('stop requested')
        source=routing.choose(n)[i]
        ep=plan[source]
        rejected=[]
        for retry in range(2):
            try:
                attempt(ep,folder)
                return
            except (RuntimeError,ConnectionError,EOFError):
                evidence=folder/'black.json'
                if not evidence.is_file():raise
                report=read(evidence)
                assert report['episode']==ep['id'] and report['reason']=='blank RGB twice'
                dst=work/'invalid-rgb'/('%03d-%d'%(i,time.time_ns()))
                dst.parent.mkdir(exist_ok=True)
                folder.rename(dst)
                rejected.append(str(dst))
                event('blank_rgb',index=i,evidence=report,attempt=retry+1,stored=str(dst))
        new=routing.choose(n,(i,source,rejected))[i]
        event('group_replaced',index=i,old=ep['id'],replacement=plan[new]['id'])
def run():
    rank,offset,count=map(int,sys.argv[1:4])
    uid=device(rank)
    import torch, model, base_receipt
    os.environ[base_receipt.KEY]=(work/'base.json').read_text()
    event('load',rank=rank,gpu=uid)
    assert digest(pt)==expected
    net=model.load(pt,P(os.environ['NAV2_MODEL']),'cuda')
    assert net.ck['update']==7200 and net.ck['signature']['model']==read(work/'base.json')[0]
    confirm(net)
    name()
    plan=read(work/'episodes.json')
    event('rollout',rank=rank,gpu=uid,requested_groups=count,weights=weights,step=7200)
    import fcntl
    (work/'groups').mkdir(exist_ok=True)
    for i in range(offset,offset+count):
        if (root/'STOP').exists():raise RuntimeError('user stop')
        folder=work/'groups'/('%03d'%i)
        if (folder/'COMPLETE.json').exists():continue
        with (work/'groups'/('%03d.lock'%i)).open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if (folder/'COMPLETE.json').exists():continue
            if folder.exists():
                dest=work/'incomplete'/('%03d-%d'%(i,time.time_ns()))
                dest.parent.mkdir(exist_ok=True)
                folder.rename(dest)
            def attempt(ep,where):
                event('group_start',rank=rank,index=i,id=ep['id'],weight=expected)
                return group_run(net,ep,where)
            run_slot(plan,i,offset+count,folder,attempt)
        event('group_done',index=i,rank=rank,peak_mib=torch.cuda.max_memory_allocated()/2**20)
if __name__=='__main__':run()
