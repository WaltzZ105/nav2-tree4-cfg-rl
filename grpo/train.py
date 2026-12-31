"""160 B320 updates per round. The full 80 decision losses on each GPU share one backward and one all-reduce."""
from common import *
import random,datetime,math,csv,io,signal,traceback
rank=int(sys.argv[1])
uid=device(rank)
import torch,numpy as np
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from training.tree4_head import loss_sums
import model,sft,base_receipt
os.environ[base_receipt.KEY]=(work/'base.json').read_text()
schedule=read(work/'schedule.json')
order_sha=digest(work/'schedule.json')
run=work/'updates'
assert schedule['batch']==320 and (schedule['dp'],schedule['micro'],schedule['accumulation'])==(4,80,1)
assert schedule['parent']==expected==digest(pt)
assert schedule['slots']==digest(work/'slots.json')
assert schedule['tree']==digest(sft.tree/'reader_protocol.json')
assert schedule['episode_hash']==digest(work/'episodes.json')
assert read(work/'trainer.json')=={p.name:digest(p) for p in P(__file__).parent.iterdir() if p.is_file()}
tag=os.environ.get('RL_ATTEMPT','01')
assert len(tag)==2 and tag.isdigit()
attempt=run/('attempt'+tag)
attempt.mkdir(parents=True,exist_ok=True)
dist.init_process_group('nccl',init_method='file://'+str(root/('dist-%d-%s'%(rd,tag))),rank=rank,world_size=4,timeout=datetime.timedelta(minutes=20))
name()
def mean(vec):
    dist.all_reduce(vec)
    return vec/4
def read_checkpoint(path):
    assert digest(path/'resume.pt')==read(path/'verified.json')['resume']
    data=torch.load(path/'resume.pt',map_location='cpu',weights_only=True,mmap=True)
    assert data['schedule']==order_sha and data['parent']==expected and data['cursor']==320*data['step']
    assert len(data['rng'])==4
    return data
def snapshot(idx,net,opt,scheduler,record):
    folder=attempt/('step-'+str(idx))
    folder.mkdir(exist_ok=True)
    rngs=[None]*4
    np_rng=np.random.get_state()
    rng=dict(python=random.getstate(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=(np_rng[0],np_rng[1].tolist(),*np_rng[2:]))
    dist.all_gather_object(rngs,rng)
    if rank==0:
        m=net.export(idx)
        d1=put_tensor(folder/'nav2.pt',m)
        data=dict(step=idx,params={k:p.detach().cpu() for k,p in net.params.items()},optimizer=opt.state_dict(),
                  scheduler=scheduler.state_dict(),rng=rngs,cursor=idx*320,schedule=order_sha,parent=expected,metrics=record)
        d2=put_tensor(folder/'resume.pt',data)
        check=torch.load(folder/'resume.pt',map_location='cpu',mmap=True,weights_only=True)
        assert check['step']==idx and check['scheduler']==data['scheduler'] and len(check['rng'])==4
        assert all(torch.equal(p,check['params'][k]) for k,p in data['params'].items())
        assert all(int(s['step'])==idx for s in check['optimizer']['state'].values()) and len(check['optimizer']['state'])>0
        assert all(torch.equal(v,check['optimizer']['state'][j][k].cpu()) for j,s in data['optimizer']['state'].items() for k,x in s.items() if torch.is_tensor(x) for v in [x.cpu()])
        assert d1==digest(folder/'nav2.pt') and d2==digest(folder/'resume.pt')
        receipt=dict(step=idx,nav2=d1,resume=d2,path=str(folder),stamp=now(),parent=expected,schedule=order_sha,attempt=tag)
        store(folder/'verified.json',receipt)
        if (run/'latest.json').is_file():store(run/'previous.json',read(run/'latest.json'))
        store(run/'latest.json',receipt)
        event('checkpoint_verified',**{k:v for k,v in receipt.items() if k!='stamp'})
    dist.barrier()
def restore(net,opt,sch):
    src=read(run/'latest.json')
    assert src['attempt']!=tag and src['schedule']==order_sha
    path=P(src['path']);assert read(path/'verified.json')==src
    assert digest(path/'nav2.pt')==src['nav2']
    data=read_checkpoint(path)
    with torch.no_grad():
        for k,p in net.params.items():p.copy_(data['params'][k])
    opt.load_state_dict(data['optimizer']);sch.load_state_dict(data['scheduler'])
    rng=data['rng'][rank]
    random.setstate(rng['python']);torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state(rng['cuda'])
    nr=rng['numpy']
    np.random.set_state((nr[0],np.asarray(nr[1],dtype=np.uint32),*nr[2:]))
    return data['step']
def main():
    assert dist.get_world_size()==4
    net=model.load(pt,P(os.environ['NAV2_MODEL']),'cuda')
    confirm(net)
    params=list(net.params.values())
    assert net.ck['update']==7200 and len(params)==len({id(p) for p in params}) and all(p.requires_grad for p in params)
    assert {s for s in net.ck['adapter']}<={s for s in net.params}
    opt=torch.optim.AdamW(params,lr=6e-7,betas=(.9,.999),weight_decay=.01,eps=1e-8,foreach=False)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    name()
    first=restore(net,opt,scheduler) if (run/'latest.json').is_file() else 0
    assert 0<=first<160 and schedule['updates']==160 and len(schedule['rl'])==40960 and len(schedule['sft'])==10240
    assert read(work/'schedule.sha.json')['sha']==order_sha
    event('training',gpu=uid,rank=rank,micro=80,dp=4,accumulation=1,global_batch=320,from_update=first,
          lr=opt.param_groups[0]['lr'],params=sum(p.numel() for p in params),schedule=order_sha)
    dist.barrier()
    for step in range(first+1,161):
        if (root/'STOP').exists():raise InterruptedError('user stop')
        check_store()
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        r0=(step-1)*256+64*rank;s0=(step-1)*64+16*rank
        rrows=schedule['rl'][r0:r0+64]
        srows=schedule['sft'][s0:s0+16]
        denom=sum(y['n'] for y in schedule['sft'][(step-1)*64:step*64])
        assert len(rrows)==64 and len(srows)==16 and denom>0
        losses=[];ratios=[];sums=[]
        anchor=torch.zeros((),requires_grad=True,device='cuda')
        def rl_loss(anchor,record,data):
            hc,ac=net.run(data['c'],data['z'])
            hu,_=net.run(data['u'],data['z'])
            _,_,lp,_,_=model.joint_policy(hc,hu,ac,record['w'],record['query'],record['action'])
            ratio=(lp-record['logp']).exp()
            adv=record['adv']
            grpo=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
            return torch.stack([grpo,ratio])+anchor*0.
        def sft_loss(anchor,data):
            hm,ac=net.run(data['c'],data['z'])
            y={k:torch.as_tensor(v,device='cuda').unsqueeze(0) for k,v in data['labels'].items()}
            return loss_sums((hm,ac),y)+anchor*0.
        for i,r in enumerate(rrows):
            p=P(r['path'])
            assert digest(p)==r['sha']
            x=torch.load(p,map_location='cpu',weights_only=True)
            # Checkpoint per example to retain the 80-example loss graph without keeping all hidden states.
            values=checkpoint(rl_loss,anchor,r,x,use_reentrant=True)
            losses.append(values[0]);ratios.append(values[1].detach())
            if i in (0,31,63):print('forward',step,i+1,'ratio',float(values[1].detach()),flush=True)
        ratio=torch.stack(ratios)
        maxerr=(ratio-1).abs().max()
        dist.all_reduce(maxerr,op=dist.ReduceOp.MAX)
        assert torch.isfinite(maxerr)
        if step==1 and maxerr.item()>1e-4:raise RuntimeError(('unmatched behavior probability',maxerr.item()))
        for s in srows:
            data=sft.example(net,s)
            sums.append(checkpoint(sft_loss,anchor,data,use_reentrant=True))
        assert len(losses)+len(sums)==80
        rl=torch.stack(losses).mean()
        heat,act=torch.stack(sums).sum(0).unbind()
        heat=heat/16;act=act*4/denom
        loss=rl+.2*(heat+act)
        assert torch.isfinite(loss)
        event('backward',rank=rank,step=step,ratio_max_deviation=maxerr.item(),local_loss=loss.item())
        loss.backward()
        for k,p in net.params.items():
            if p.grad is None:raise RuntimeError('missing gradient '+k)
            dist.all_reduce(p.grad)
            p.grad.mul_(.25)
        gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        assert float(gn)>0
        probes={group:next(k for k,p in net.params.items() if group in k and p.grad.norm().item()>0) for group in ['head.hm_head','head.ac_head','proj.','lora_B']}
        before={k:net.params[v].detach().clone() for k,v in probes.items()}
        opt.step();scheduler.step()
        changed={k:float((net.params[probes[k]].detach()-v).norm()) for k,v in before.items()}
        assert all(a>0 and math.isfinite(a) for a in changed.values())
        with torch.no_grad():
            vals=mean(torch.stack([loss,rl,heat,act,ratio.mean(),((ratio-1).abs()>.2).float().mean(),gn]))
        torch.cuda.synchronize()
        rec=dict(step=step,round=rd,global_rl_step=(rd-1)*160+step,attempt=tag,lr=opt.param_groups[0]['lr'],global_batch=320,micro=80,dp=4,accumulation=1,real=320,rl_samples=256,sft_samples=64,
                 ratio_max_deviation=maxerr.item(),seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                 reserved_gib=torch.cuda.max_memory_reserved()/2**30,changes=changed,rank=rank,**dict(zip(['loss','grpo','heat','action','ratio','clip_fraction','grad_norm'],vals.tolist())))
        event('update',**rec)
        store(attempt/f'rank{rank}-step{step}.json',rec)
        if rank==0:
            rows=[read(f) for f in sorted(attempt.glob('rank0-step*.json'))]
            buf=io.StringIO();wr=csv.DictWriter(buf,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
            save(attempt/'training.csv',buf.getvalue().encode())
        if step==1 or step%10==0:
            snapshot(step,net,opt,scheduler,rec)
            if rank==0:
                latest=read(run/'latest.json')
                assert latest['step']==step and latest['schedule']==order_sha
                rows={}
                for f in sorted(run.glob('attempt*/rank0-step*.json')):
                    row=read(f)
                    if row['step']<=step:rows[row['step']]=row
                assert set(rows)==set(range(1,step+1))
                buf=io.StringIO();wr=csv.DictWriter(buf,fieldnames=list(rec));wr.writeheader();wr.writerows(rows[i] for i in sorted(rows))
                save(run/'training.csv',buf.getvalue().encode())
            dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':
    try:main()
    except BaseException as e:
        event('train_error',error=str(e)[:240],rank=rank)
        raise
