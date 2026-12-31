import os, sys, time, json, hashlib, ctypes
from pathlib import Path as P

def name():
    if sys.platform=="linux":
        ctypes.CDLL(None).prctl(15,b'robotwin',0,0,0)

name()
os.umask(0o077)
code=P(__file__).resolve().parent
root=code.parent
ref=P(os.environ['NAV2_RL_REPO']).resolve()
base=ref/'policy'
pt=P(os.environ['NAV2_RL_INIT']).resolve()
persistent=P(os.environ['NAV2_RL_STORE']).resolve()
out=persistent/root.name
rd=int(os.environ.get('RL_ROUND','1'))
assert rd in (1,2,3)
work=out/f'round{rd}'
stages=root/'backend'
evsrc=ref/'evaluation'
config=json.loads((code/'config.json').read_bytes())
startpt=pt
weights=(0.5,1.0,1.5,2.0)
expected='af9036ca6c35e70ccd88b03b7065253de17d3e6a76b5238c230b596fa49b5ec2'
def read(p):
    return json.loads(p.read_bytes())
scenes=P(os.environ['NAV2_TRAIN_SCENES']).resolve()
seed=20261230+rd*1000
def now():
    return time.strftime('%Y-%m-%d %H:%M:%S %z')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(4194304),b''):
            h.update(data)
    return h.hexdigest()
initial=expected
def check_evals(record,index):
    # F03's first round already evaluated both coefficients.
    assert record['round']==index
    labels={'1.0','1.5'} if index==1 else {'1.5'}
    assert set(record['eval'])==labels
    assert all(m['n']==config['eval_n'] for m in record['eval'].values())

if rd>1:
    previous=out/f'round{rd-1}'
    done=read(previous/'COMPLETE.json')
    rec=read(previous/'updates/latest.json')
    assert rec['step']==160 and rec['nav2']==done['weight']
    check_evals(done,rd-1)
    pt=P(rec['path'])/'nav2.pt'
    expected=rec['nav2']
def confirm(net):
    assert net.ck['update']==7200
    if rd==1:assert 'rl_update' not in net.ck
    else:assert net.ck['rl_round']==rd-1 and net.ck['rl_update']==160 and net.ck['rl_total']==160*(rd-1)
def save(p,data):
    p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    tmp=p.with_name('.'+p.name+'.'+str(os.getpid())+'.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if tmp.read_bytes()!=data:
        raise IOError('failed readback '+str(p))
    tmp.replace(p)
def store(p,val):
    save(p,(json.dumps(val,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n').encode())
def check_store():
    if not persistent.is_dir() or not os.access(persistent,os.W_OK) or persistent.stat().st_dev==root.stat().st_dev:
        raise OSError('private volume unavailable')

def event(tag,**details):
    record=dict(phase=tag,iteration=rd,attempt_id=os.getenv("RL_ATTEMPT"),pid=os.getpid(),stamp=now(),time=time.time(),**details)
    logs=work/'events'
    logs.mkdir(exist_ok=True,parents=True)
    store(logs/(str(time.time_ns())+'-'+str(os.getpid())+'.json'),record)
    store(work/('state-'+str(os.getpid())+'.json'),record)
    print(json.dumps(record),flush=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def put_tensor(p,x):
    import torch
    p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part')
    with tmp.open('wb') as f:
        torch.save(x,f)
        f.flush();os.fsync(f.fileno())
    h=digest(tmp)
    data=torch.load(tmp,map_location='cpu',weights_only=True,mmap=True)
    assert set(data)==set(x) and not p.exists()
    tmp.replace(p)
    return h
gpu_ids=os.environ.get('NAV2_RL_GPUS','').split(',')
if len(set(gpu_ids))!=4 or len(gpu_ids)!=4 or not all(u.startswith('GPU-') for u in gpu_ids):
    raise ValueError('Specify four dedicated A800 UUIDs in physical index order')
GPUS={u:i for i,u in enumerate(gpu_ids)}
import subprocess as sp
def query(topic):
    raw=sp.check_output(['nvidia-smi','--query-'+topic,'--format=csv,noheader,nounits'],timeout=15,text=True)
    return [[s.strip() for s in line.split(',')] for line in raw.splitlines() if line.strip()]
def gpus():
    return query('gpu=index,uuid,name,memory.used,utilization.gpu')
def procs():
    return query('compute-apps=gpu_uuid,pid')
def idle():
    cards=gpus()
    in_use={u for u,pid in procs()}
    return [u for i,u,n,mb,util in cards if u in GPUS and 'A800' in n and GPUS[u]==int(i) and u not in in_use and int(mb)<32 and int(util)==0]
def sim_env():
    env=dict(os.environ)
    env['PYTHONPATH']=str(base)+':'+str(code)+':'+env.get('NAV2_SIM_PYTHONPATH','')
    env['LD_LIBRARY_PATH']=env.get('NAV2_SIM_LD_LIBRARY_PATH','')
    env.pop('LD_PRELOAD',None)
    return env

def device(rank):
    u=list(GPUS)[rank]
    assert GPUS[u]==rank and u in idle(),(rank,idle())
    os.environ['CUDA_VISIBLE_DEVICES']=u
    import torch,random,numpy as np
    random.seed(seed+rank);np.random.seed(seed+rank);torch.manual_seed(seed+rank)
    assert torch.cuda.device_count()==1 and 'A800' in torch.cuda.get_device_name()
    torch.cuda.init()
    torch.cuda.set_device(0)
    torch.cuda.synchronize()
    for attempt in range(18):
        active={int(p) for v,p in procs() if v==u}
        if active:break
        time.sleep(.5)
    print('owner',rank,u,os.getpid(),active,flush=True)
    assert active=={os.getpid()}
    check_store()
    name()
    return u
