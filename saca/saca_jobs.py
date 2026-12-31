"""Audit old F04 groups or score a new round. Resampling runs in a separate worker phase."""
import os,sys,subprocess,tempfile,time
from pathlib import Path
from saca_data import load_group,checked,attempt_path,repaired,compare_archive
from saca_rules import WS, PAPER, audit,route,require

def score_group(src,dst,settings,models):
    import common as c
    from PIL import Image
    if (dst/'verified.json').exists():
        checked(src,dst,settings)
        return
    ep,traces,key=load_group(src)
    landmarks=models.landmarks(ep['instruction'])
    def child(mode,*extra):
        subprocess.run([os.environ['NAV2_SIM_PYTHON'],'-Bu',str(c.code/'saca_render.py'),
                        mode,str(src),tmp,*map(str,extra)],env=c.sim_env(),check=True)
    with tempfile.TemporaryDirectory(prefix='robotwin-') as tmp:
        child('frames')
        audits=[]
        for j,tr in enumerate(traces):
            def observation(t,li):
                if (c.root/'STOP').exists():
                    raise InterruptedError('stop')
                path=Path(tmp)/('%d-%03d.png'%(j,t))
                with Image.open(path) as im:
                    return models.observe(im.convert('RGB'),li)
            audits.append(audit(landmarks,len(tr['steps']),observation))
            print('audited',src.name,j,len(tr['steps']),flush=True)
        plan=route(traces,audits,settings['stage'],settings['m'])
        teacher=None
        j=plan['anchor']
        if j is not None and plan['cuts'][j] is not None:
            child('expert',j,plan['cuts'][j])
            teacher=c.read(Path(tmp)/'expert.json')
    c.store(dst/'scores.json',dict(input=key,settings=settings,landmarks=landmarks,
            raw_landmarks=getattr(models,'raw_outputs',[]),audit=audits,plan=plan,teacher=teacher))
    print('group',src.name,'landmarks',landmarks,'div',[a['div'] for a in audits],
          'wins',plan['wins'],'anchor',plan['anchor'],'repairs',plan['repairs'],flush=True)
    c.store(dst/'verified.json',dict(sha=c.digest(dst/'scores.json')))
    checked(src,dst,settings)

def run_repairs(src,dst,settings,retry):
    traces,plan,_=checked(src,dst,settings)
    for j in plan['repairs']:
        cut=plan['cuts'][j]
        for attempt in range(PAPER['repairs']):
            job=attempt_path(dst,j,attempt)
            if not (job/'COMPLETE.json').exists():
                if job.exists():
                    job.rename(job.with_name(job.name+'.partial-'+str(time.time_ns())))
                retry(job,traces[j],cut,attempt)
            _,_,ok=repaired(traces[j],dst,j,cut,attempt)
            if ok:
                break

def main():
    import common as c
    from saca_pgsa import Perception
    settings=c.config['saca']
    require(settings['paper']==PAPER, 'inconsistent configuration')
    c.check_store()
    if sys.argv[1]=='archive':
        # Offline audit has no collection, training, or writes to the source directory.
        src=Path(sys.argv[2]).resolve(strict=True)
        require(src.name.startswith('round') and src.parent.name in ('formal03','formal04'),
                'expected an existing F03/F04 round directory')
        require(c.out.resolve().parent==src.parent.parent and c.out.resolve()!=src.parent,
                'use separate output directory on persistent storage')
        dst=c.out/'audit-only'/src.parent.name/src.name
        n=c.read(src/'schedule.json')['groups']
        rank=int(sys.argv[3])
        phase='score'
        stride=1
    else:
        rank,phase,n=int(sys.argv[1]),sys.argv[2],int(sys.argv[3])
        src,dst=c.work,c.work/'saca'
        stride=4
    require(phase in ('score','repair') and rank in range(4),'invalid stage')
    c.device(rank)
    if phase=='score':
        models=Perception(settings['models'],'cuda')
    else:
        import model,collect,base_receipt
        os.environ[base_receipt.KEY]=(c.work/'base.json').read_text()
        require(c.digest(c.pt)==c.expected, 'changed repair policy')
        net=model.load(c.pt,Path(os.environ['NAV2_MODEL']),'cuda')
        c.confirm(net)
    for i in range(0 if stride==1 else rank,n,stride):
        if (c.root/'STOP').exists():
            raise InterruptedError('stop')
        c.check_store()
        orig=src/'groups'/('%03d'%i)
        path=dst/orig.name
        if phase=='score':
            score_group(orig,path,settings,models)
        else:
            def retry(job,trace,cut,attempt):
                collect.group_run(net,c.read(orig/'episode.json'),job,
                                  repair=(trace,cut,attempt))
            run_repairs(orig,path,settings,retry)
        print('completed',phase,i,flush=True)
    if stride==1:
        report=compare_archive(src,dst,settings)
        c.store(dst/'comparison.json',report)
        print(report['counts'],flush=True)

if __name__=='__main__':
    main()
