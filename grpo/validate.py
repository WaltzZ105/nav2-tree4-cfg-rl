"""R2R-CE val_unseen. Same pinned SJTU Habitat runner, panel and scorer at the configured guidance weight."""
from common import *
import gzip,tempfile,socket
episodes=P(os.environ['NAV2_EVAL_SCENES'])/'val_unseen.json.gz'
panel=evsrc/'panel1839.json'
runner=evsrc/'runner.py'
def bindings():
    assert digest(evsrc/'SHA256SUMS')=='185d40cab833f9aebbdaa0b16b8bc49e346b832fb88bf1d8ea2bb811b56a097d'
    assert digest(panel)=='34768d450918b67bc440a536eecb88671c8d698659d638f3d8910eb0c46fc65b'
    assert digest(episodes)=='1767a407e2c8a011fbb7abece76cd64c5b39ff9fa0e9e340ebdce5a490d167c3'
    db=json.loads(gzip.decompress(episodes.read_bytes()))['episodes']
    traj={(P(x['scene_id']).parent.name,str(x['episode_id'])):x['trajectory_id'] for x in db}
    keys=[tuple(k) for k in read(panel)]
    assert len(keys)==len(traj)==1839 and set(keys)==set(traj) and len(set(traj.values()))==613
    return keys,traj
def runner_env():
    e=sim_env()
    e['PYTHONPATH']=str(evsrc)+':'+str(base)+':'+os.getenv('NAV2_SIM_PYTHONPATH','')
    e.update(HABITAT_SIM_LOG='quiet',MAGNUM_LOG='quiet')
    return e
def evaluate(i,w,rootdir,info,ck):
    uid=device(i)
    import torch,model,base_receipt
    from training.cfg import null_messages
    from rgb_transport import respond
    os.environ[base_receipt.KEY]=(work/'base.json').read_text()
    net=model.load(ck,P(os.environ['NAV2_MODEL']),'cuda')
    assert net.ck['rl_round']==rd and net.ck['rl_update']==160 and net.ck['rl_total']==160*rd
    assert net.ck['rl_parent_sha']==expected
    name()
    @torch.no_grad()
    def greedy(ex):
        cond,feat,z=net.encode(ex)
        hc,ac=net.run(cond,feat)
        blank,_,_=net.encode(dict(images=ex['images'],messages=null_messages(len(ex['images']))),z)
        hu,_=net.run(blank,feat)
        h=hc.float()+(w-1.)*(hc.float()-hu.float())
        return dict(model.decode(h,ac),guidance=w)
    event('eval_worker',rank=i,gpu=uid,weight=info['weight'],w=w)
    with tempfile.TemporaryDirectory(prefix='rt-',dir='/tmp') as tmp, socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server:
        address=str(P(tmp)/'eval')
        server.bind(address);server.settimeout(480);server.listen(1)
        cmd=[os.environ['NAV2_SIM_PYTHON'],'-Bu','-c',
             "import runpy,sys;from job import name_job;name_job();sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')",
             str(runner),'--config',str(evsrc/'vln_r2r.yaml'),'--panel',str(panel),
             '--episodes',str(episodes),'--scenes',os.environ['NAV2_EVAL_SCENES'],'--socket',address,
             '--out',str(rootdir),'--shard',str((i*460)%1839),'--shards','1','--run-id',info['run_id']]
        proc=sp.Popen(cmd,cwd=evsrc,env=runner_env(),stdin=sp.DEVNULL)
        try:
            conn,_=server.accept()
            conn.settimeout(420)
            with conn,conn.makefile('rwb') as stream:respond(stream,greedy)
            assert proc.wait(timeout=240)==0
        finally:
            if proc.poll() is None:proc.terminate();proc.wait(timeout=45)
    event('eval_worker_done',w=w,rank=i)
def main():
    who,label=sys.argv[1:]
    assert rd in (2,3) and label=='1.5' and config['eval']==[1.5]
    w=float(label)
    keys,traj=bindings()
    receipt=read(work/'updates/latest.json')
    ck=P(receipt['path'])/'nav2.pt'
    assert receipt['step']==160 and digest(ck)==receipt['nav2']
    rootdir=work/('eval-w'+label)
    rootdir.mkdir(exist_ok=True)
    info=dict(mode='full',update=160*rd,round_step=160,iteration=rd,weight=receipt['nav2'],
              episodes=1839,hfov=90,chunk=4,history_frames=8,history_actions=False,split='R2R-CE val_unseen',
              guidance=w,panel_sha=digest(panel),script_sha=digest(runner),condition='greedy',
              stationary_gt=25,strict_success_m=3,limit=400,backend=digest(work/'trainer.json'))
    info['run_id']=sha(json.dumps(info,sort_keys=True).encode())
    if who!='score':
        if int(who)==0:store(rootdir/'run.json',info)
        return evaluate(int(who),w,rootdir,info,ck)
    sys.path.insert(0,str(evsrc))
    import results
    assert read(rootdir/'run.json')==info
    if not (rootdir/'VERIFIED.json').exists():
        results.finish(rootdir,info,keys,traj)
        scores=read(rootdir/'summary.json')['scores']['overall']
        files={f.name:digest(f) for f in sorted((rootdir/'episodes').glob('*.json'))}
        assert len(files)==scores['n']==1839
        assert all(all(d['guidance']==w for d in read(rootdir/'episodes'/f)['trace']) for f in files)
        store(rootdir/'VERIFIED.json',dict(stamp=now(),weight=receipt['nav2'],w=w,metrics=scores,episodes=files,
              csv=digest(rootdir/'episodes.csv'),summary=digest(rootdir/'summary.json')))
    v=read(rootdir/'VERIFIED.json')
    assert v['weight']==receipt['nav2'] and v['w']==w and v['summary']==digest(rootdir/'summary.json') and v['csv']==digest(rootdir/'episodes.csv')
    assert len(v['episodes'])==1839 and all(digest(rootdir/'episodes'/f)==h for f,h in v['episodes'].items())
if __name__=='__main__':main()
