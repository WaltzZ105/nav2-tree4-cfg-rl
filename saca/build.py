"""Materialize isolated Tree4 training sources. No ssh, model initialization or job submission."""
import argparse, hashlib, json, re
from pathlib import Path
from saca_rules import PAPER, require

HERE=Path(__file__).resolve().parent
F04=HERE.parent/'grpo'
D14=HERE.parent/'expert'
def sha(data):
    return hashlib.sha256(data).hexdigest()

def edit(src,before,after):
    require(src.count(before)==1, 'F04 hook missing or ambiguous: '+before[:90])
    return src.replace(before,after)

def source(name):
    return (F04/name).read_text()

def collect():
    s=edit(source('collect.py'),'folder,greedy=False):',
           '''folder,greedy=False,repair=None):
    branches=weights if repair is None else (repair[0]['summary']['w'],)''')
    s=edit(s,"    host,client=socket.socketpair()",'''    if repair is not None:
        store(folder/'repair.json',dict(w=branches[0],cut=repair[1],attempt=repair[2]))
    host,client=socket.socketpair()''')
    s=edit(s,'for w in weights:', 'for w in branches:')
    s=edit(s,'for w in weights}', 'for w in branches}')
    s=edit(s,'                    gen=torch.Generator', '''                    if repair is not None:
                        rng_seed=int(sha(f"{rng_seed}/repair/{repair[1]}/{repair[2]}".encode())[:15],16)
                    gen=torch.Generator''')
    s=edit(s,"mode='eval' if greedy else 'train'","mode='repair' if repair is not None else ('eval' if greedy else 'train')")
    # Replaying through the regular RGB wire also reconstructs the correct visual history.
    return edit(s,'                        nonlocal t','''                        nonlocal t
                        if repair is not None and t<repair[1]:
                            old=dict(repair[0]['decisions'][t//4])
                            for k in ('t','frames','num_images'):
                                old.pop(k,None)
                            t+=4
                            return old''')

def train():
    s=edit(source('train.py'),'    params=list(net.params.values())','''    import saca_loss
    assert schedule['saca']==config['saca'] and digest(startpt)==initial
    frozen=model.load(startpt,P(os.environ['NAV2_MODEL']),'cuda')
    assert frozen.ck['update']==7200 and 'rl_update' not in frozen.ck
    for v in frozen.params.values():v.requires_grad_(False)
    params=list(net.params.values())''')
    p=s.index('            hc,ac=net.run')
    q=s.index('        def sft_loss',p)
    s=s[:p]+'''            return saca_loss.sample(net,frozen,record,data,model.joint)+anchor*0.
'''+s[q:]
    s=edit(s,'losses=[];ratios=[];sums=[]','losses=[];ratios=[];sums=[];parts=[]')
    s=edit(s,'losses.append(values[0]);ratios.append(values[1].detach())',
           'losses.append(values[0]);ratios.append(values[1].detach());parts.append(values[2:].detach())')
    s=edit(s,'        event(\'update\',**rec)', '''        rec['policy_total']=rec.pop('grpo')
        components=mean(torch.stack(parts).mean(0))
        rec.update(zip(['grpo','align','correct','repair','reference_kl'],components.tolist()))
        event('update',**rec)''')
    return s

def plan():
    s=source('plan.py')
    s=s[:s.index('def summary(')]+'''from saca_data import training_group
def group(folder):
    return training_group(folder,work/'saca'/folder.name,config['saca'])
'''+s[s.index('def plan('):]
    s=edit(s,'sft_coeff=.2,alpha=1.,',"sft_coeff=.2,saca=config['saca'],")
    return edit(s,'    event(\'planned\',','''    picked=rows[:40960]
    event('saca_rows',aligned=sum(r['align'] for r in picked),
          corrected=sum(bool(r['positive']) for r in picked),repaired=sum(r['repair'] for r in picked),
          failed_stop_positive=sum(r['bad_stop'] and r['adv']>0 for r in picked),
          grpo=sum(r['adv']!=0 for r in picked))
    event('planned',''')

def flow(confighash):
    s=source('flow.py')
    s=edit(s,"assert rd in (2,3)","assert rd in (1,2,3)")
    s=edit(s,'a451452111472263a98d6f61a5cf54fbab7058bf2e8376d6793cebb1c313def7',confighash)
    s=edit(s,"        check_evals(read(out/'round1/COMPLETE.json'),1)\n        for i in (2,3):",
           '        for i in (1,2,3):')
    s=edit(s,"        rc=sp.run([sys.executable,'-Bu',stages/'plan.py',str(n)]).returncode",
           """        reuse=rd==1 and (work/'matched-source.json').exists()
        size=max(n,read(work/'matched-source.json')['count']) if reuse else n
        launch(code/'saca_jobs.py',['score',size],path/f'score-{n}')
        if reuse:
            import saca_first
            saca_first.compare()
        if config['saca']['stage']==3:
            launch(code/'saca_jobs.py',['repair',n],path/f'repair-{n}')
        rc=sp.run([sys.executable,'-Bu',stages/'plan.py',str(n)]).returncode""")
    return edit(s,'Run code/start.py to check the F03 handoff and acquire both locks',
                'Run code/saca_entry.py to check the matched audit and acquire the run lock')

def build(dest,stage,m,guard,models):
    name=dest.name
    require(re.fullmatch(r'saca-[a-zA-Z0-9_-]+',name) and not dest.exists(),'choose a NEW saca-* directory')
    require(stage in (1,2,3) and (stage==1 and m is None or stage>1 and m in (1,2,3)),
            'supply --m 1, 2 or 3 for RL2 / RL3 only')
    require(set(models)=={'qwen','clip','dino','sam3'} and
            all(Path(x).is_absolute() for x in models.values()),'four absolute local model directories required')
    manifest=json.loads((HERE/'inputs.json').read_text())
    for k,h in manifest.items():
        require(sha((HERE/k).read_bytes())==h, 'review changed source: '+k)
    config=json.loads(source('config.json'))
    config.pop('alpha')
    config.update(run=name,saca=dict(stage=stage,m=m,guard=guard,paper=PAPER,models=models))
    conf=json.dumps(config,indent=2,sort_keys=True)+'\n'
    shell=source('robotwin')
    s=source('common.py')
    s=edit(s,"stages=root/'backend'","stages=code")
    s=edit(s,"{'1.0','1.5'} if index==1 else {'1.5'}","{'1.5'}")
    s=s.replace("    # F03's first round already evaluated both coefficients.\n","")
    sim=edit(source('simulator.py'),"                for w in weights:",
          """                job=group/'repair.json'
                branches=(read(job)['w'],) if job.exists() else weights
                for w in branches:""")
    model=edit(source('model.py'),"rl_version='SJTU-CFG-GRPO-formal04'","rl_version='SJTU-CFG-GRPO-"+name+"'")
    files={'common.py':s,'collect.py':collect(),'simulator.py':sim,'model.py':model,
           'flow.py':flow(sha(conf.encode())),'train.py':train(),'plan.py':plan(),'config.json':conf}
    for f in ('routing.py','sft.py','clean.py','paths.py','exclude.json','precheck.py','validate.py'):
        files[f]=source(f)
    files['validate.py']=edit(files['validate.py'],"assert rd in (2,3) and label=='1.5'",
                              "assert rd in (1,2,3) and label=='1.5'")
    for f in HERE.glob('saca_*.py'):
        files[f.name]=f.read_text()
    packaged={f:txt.encode() for f,txt in files.items()}
    for k in manifest:
        if k.startswith('../expert/'):
            packaged[Path(k).name]=(HERE/k).read_bytes()
    for f,data in packaged.items():
        if f.endswith('.py'):
            compile(data,f,'exec')
    dest.mkdir(mode=0o700)
    code=dest/'code'
    code.mkdir(mode=0o700)
    for f,data in packaged.items():
        (code/f).write_bytes(data)
        require((code/f).read_bytes()==data,'bundle readback')
    (dest/'robotwin').write_text(shell)
    (dest/'manifest.json').write_text(json.dumps({k:sha(v) for k,v in packaged.items()},indent=2,sort_keys=True))
    return code

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--stage',type=int,choices=(1,2,3),required=True)
    p.add_argument('--m',type=int)
    p.add_argument('--guard',action='store_true')
    p.add_argument('--models',type=Path,required=True)
    a=p.parse_args()
    print(build(a.dest,a.stage,a.m,a.guard,json.loads(a.models.read_text())))
