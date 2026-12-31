"""Three rounds. Never use evaluation outcomes to change sampling or the next parent."""
from common import *
import fcntl,shutil,gzip,importlib.metadata as md,signal,traceback
def fixed(p,v):
    if p.is_file():assert read(p)==v,str(p)
    else:store(p,v)
def archive(src,label):
    sums={}
    for f in sorted(src.iterdir()):
        if not f.is_file():continue
        target=out/label/f.name
        if not target.is_file():save(target,f.read_bytes())
        assert digest(f)==digest(target)
        sums[f.name]=digest(f)
    fixed(out/(label+'.json'),sums)
    return sums

def eval_labels():
    assert config['eval']==[1.5] and config['eval_n']==1839
    assert weights==(0.5,1.0,1.5,2.0) and tuple(config['weights'])==weights
    return tuple(map(str,config['eval']))

def check():
    assert rd in (2,3)
    eval_labels()
    assert __debug__ and P(sys.prefix).name=='robotwin' and not os.environ['CUDA_VISIBLE_DEVICES']
    check_store()
    work.mkdir(exist_ok=True,parents=True)
    assert digest(code/'config.json')=='a451452111472263a98d6f61a5cf54fbab7058bf2e8376d6793cebb1c313def7'
    assert (config['rounds'],config['updates_per_round'],config['rl_per_step'],config['sft_per_step'])==(3,160,256,64)
    assert config['micro']*config['dp']*config['accumulation']==config['global_batch']==320
    assert digest(pt)==expected and digest(base/'SHA256SUMS')=='85e38ea07e5c551b50930f14e2787b96c92f3647fad64d95f263b3ee4febb8ad'
    hashes={name:h for h,name in (row.split() for row in (base/'SHA256SUMS').read_text().splitlines())}
    for name in ['base_receipt.py', 'rgb_transport.py', 'settings.py', 'training/__init__.py', 'training/cfg.py', 'training/memory.py', 'training/query_ids_512.npy', 'training/tree4_head.py', 'training/tree4_labels.py', 'visual_tokens.py']:
        assert digest(base/name)==hashes[name],name
    assert digest(evsrc/'SHA256SUMS')=='185d40cab833f9aebbdaa0b16b8bc49e346b832fb88bf1d8ea2bb811b56a097d'
    sp.run(['sha256sum','--check','--quiet','SHA256SUMS'],cwd=evsrc,check=True)
    from base_receipt import prepare
    meta=prepare(P(os.environ['NAV2_MODEL']))
    assert json.loads(meta)[0]=='23b12388d6c5267dca955940f91696a01bc905d67ceb4acfc0f37f5569654913'
    save(work/'base.json',meta.encode())
    archive(code,'collector')
    frozen=out/'initial/nav2.pt'
    if not frozen.is_file():
        frozen.parent.mkdir(exist_ok=True)
        tmp=frozen.with_suffix('.tmp')
        shutil.copyfile(startpt,tmp)
        assert digest(tmp)==initial
        tmp.replace(frozen)
    assert digest(frozen)==initial
    pool=root/'pools'/f'round{rd}.json.gz'
    fixed(out/f'round{rd}-pool.json',dict(file=pool.name,sha=config[f'round{rd}']))
    assert digest(pool)==config[f'round{rd}']
    if not (out/'pools'/pool.name).exists():save(out/'pools'/pool.name,pool.read_bytes())
    assert digest(out/'pools'/pool.name)==digest(pool)
    plan=json.loads(gzip.decompress(pool.read_bytes()))
    assert len(plan)==len({e['id'] for e in plan})==config['max_groups']
    assert all(e['id'].startswith(('R2R','RxR')[i%2]+'/train/') for i,e in enumerate(plan))
    from clean import select
    plan=select(rd,plan)
    assert len(plan)==1940 and plan==read(out/f'eligible{rd}.json')
    fixed(work/'episodes.json',plan)
    for sc in {e['sc'] for e in plan}:
        glb=scenes/sc/(sc+'.glb')
        assert glb.is_file() and glb.with_suffix('.navmesh').is_file()
    if not (work/'inputs.json').exists():
        store(work/'inputs.json',dict(parent=str(pt),parent_sha=expected,initial=initial,round=rd,
              root_model=json.loads(meta)[0],seed=seed,config=config,env=sys.prefix,python=sys.version,
              gpu=gpus(),collector_sha=digest(out/'collector.json'),routes=digest(work/'episodes.json'),
              packages={s.metadata.get('Name','?'):s.version for s in md.distributions()},
              reference={str(f.relative_to(ref)):digest(f) for f in base.rglob('*') if f.is_file() and '__pycache__' not in str(f)}))
    inp=read(work/'inputs.json')
    assert inp['parent_sha']==expected and inp['routes']==digest(work/'episodes.json') and inp['config']==config
    event('round_ready',parent=expected,seed=seed,config=config,devices=idle())
def stop():
    if (root/'STOP').exists():raise InterruptedError('stop requested')
    check_store()
def launch(script,args,logs):
    stop()
    while True:
        if len(idle())==4 and shutil.disk_usage(work).free>120*2**30 and os.statvfs(work).f_favail>45000:
            time.sleep(2)
            if len(idle())==4:break
        event('waiting',devices=idle(),disk=shutil.disk_usage(work).free,files=os.statvfs(work).f_favail)
        time.sleep(45);stop()
    ps=[]
    logs.mkdir(exist_ok=False,parents=True)
    try:
        for i in range(4):
            with (logs/f'{i}.log').open('xb') as f:
                ps.append(sp.Popen([sys.executable,'-Bu',str(script),str(i),*map(str,args)],stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True))
        event('launched',script=script.name,params=args,pids=[p.pid for p in ps],logs=str(logs))
        last=time.monotonic();sizes=None
        while True:
            stop()
            status=[p.poll() for p in ps]
            if any(s not in (None,0) for s in status):raise RuntimeError((script.name,status))
            if all(s==0 for s in status):break
            length=[(logs/f'{i}.log').stat().st_size for i in range(4)]
            if length!=sizes:sizes=length;last=time.monotonic()
            if time.monotonic()-last>1800:raise TimeoutError('no worker progress for 30 min')
            time.sleep(6)
    finally:
        for p in ps:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for p in ps:
            try:p.wait(timeout=25)
            except sp.TimeoutExpired:
                if p.poll() is None:os.killpg(p.pid,signal.SIGKILL)
                p.wait()
def complete_groups(n):
    return all((work/'groups'/('%03d'%i)/'COMPLETE.json').is_file() for i in range(n))
def runround(path):
    check()
    n=500
    while not (work/'schedule.json').exists():
        assert n<=1940
        if not complete_groups(n):
            launch(code/'collect.py',[0,n],path/f'roll-{n}')
        assert complete_groups(n)
        event('collected',groups=n,trajectories=4*n)
        while not (root/'verified-backend.json').exists():
            stop();event('waiting_backend');time.sleep(30)
        backend()
        rc=sp.run([sys.executable,'-Bu',stages/'plan.py',str(n)]).returncode
        if rc==75:
            n+=32
            continue
        if rc:raise RuntimeError(('plan',rc))
        break
    backend()
    s=read(work/'schedule.json')
    assert len(s['rl'])==40960 and len(s['sft'])==10240 and s['updates']==160 and s['parent']==expected
    assert complete_groups(s['groups']) and s['micro']*s['dp']*s['accumulation']==320
    fixed(work/'schedule.sha.json',dict(sha=digest(work/'schedule.json')))
    last=work/'updates/latest.json'
    if not last.exists() or read(last)['step']<160:launch(stages/'train.py',[],path/'train')
    checkpoint=read(last)
    folder=P(checkpoint['path'])
    assert checkpoint['step']==160 and checkpoint['schedule']==digest(work/'schedule.json')
    assert digest(folder/'nav2.pt')==checkpoint['nav2'] and digest(folder/'resume.pt')==checkpoint['resume']
    event('trained',updates=160,weight=checkpoint['nav2'])
    scores={}
    for w in eval_labels():
        dest=work/('eval-w'+w)
        if not (dest/'VERIFIED.json').is_file():launch(stages/'validate.py',[w],path/('eval-'+w))
        sp.run([sys.executable,'-Bu',stages/'validate.py','score',w],check=True)
        scores[w]=read(dest/'VERIFIED.json')['metrics']
        assert scores[w]['n']==config['eval_n']
        event('evaluated',w=w,metrics=scores[w])
    store(work/'COMPLETE.json',dict(round=rd,parent=expected,weight=checkpoint['nav2'],eval=scores,stamp=now()))
    event('round_complete',weight=checkpoint['nav2'])
def backend():
    manifest=archive(stages,'backend')
    assert manifest==read(root/'verified-backend.json')
    fixed(work/'trainer.json',manifest)
def engine():
    work.mkdir(exist_ok=True,parents=True)
    for i in range(1,100):
        tag='%02d'%i
        if not (work/('attempt'+tag)).exists():break
    os.environ['RL_ATTEMPT']=tag
    path=work/('attempt'+tag)
    path.mkdir()
    event('starting',parent=expected,attempt=tag,logs=str(path))
    try:
        runround(path)
    except BaseException as e:
        traceback.print_exc()
        event('interrupted',attempt=tag,error=repr(e)[:500])
        raise
def sequence():
    with (root/'lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_evals(read(out/'round1/COMPLETE.json'),1)
        for i in (2,3):
            folder=out/f'round{i}'
            if (folder/'COMPLETE.json').exists():continue
            for retry in range(4):
                stop()
                child=sp.run([sys.executable,'-Bu',__file__,'round'],env=dict(os.environ,RL_ROUND=str(i)))
                if child.returncode==0 and (folder/'COMPLETE.json').exists():break
                stop()
                if retry==3:raise RuntimeError(('round failed',i))
                print(now(),'retry',i,retry+1,flush=True)
                time.sleep(60)
        results=[read(out/f'round{i}/COMPLETE.json') for i in range(1,4)]
        for i,result in enumerate(results,1):check_evals(result,i)
        store(out/'COMPLETE.json',dict(stamp=now(),updates=480,results=results,
           best_by_sr={w:max(results,key=lambda a:(a['eval'][w]['sr'],a['eval'][w]['spl']))['round'] for w in eval_labels()}))
        print(now(),'all three rounds complete',flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['round']:engine()
    else:raise SystemExit('Run code/start.py to check the F03 handoff and acquire both locks')
