"""Explicit entry points for a NEW build. Never attaches to the running F04 coordinator."""
import argparse,fcntl,os,sys,subprocess
from pathlib import Path
import common as c
from saca_rules import require
from saca_data import digest

def preflight():
    require(__debug__ and c.rd==1 and c.root.name==c.config['run']
            and c.root.name.startswith('saca-') and c.code==c.root/'code',
            'only use a new saca-* bundle on the configured host')
    require(Path(sys.prefix).name=='robotwin' and not os.environ['CUDA_VISIBLE_DEVICES'],
            'use the robotwin wrapper')
    c.check_store()
    require({int(k):u for k,u,n,*_ in c.gpus() if u in c.GPUS and 'A800' in n} ==
            {i:u for u,i in c.GPUS.items()}, 'check allocated A800 indices and UUIDs')
    require(c.digest(c.startpt)==c.initial, 'initial model changed')
    manifest=c.read(c.root/'manifest.json')
    require(manifest=={p.name:digest(p) for p in c.code.iterdir() if p.is_file()},
            'bundle changed after build')
    import flow
    flow.archive(c.code,'collector')
    flow.fixed(c.out/'manifest.json',manifest)
    for key,path in c.config['saca']['models'].items():
        p=Path(path)
        require(p.is_dir() and (p/'config.json').is_file(), 'missing '+key)
        files={str(f.relative_to(p)):digest(f) for f in sorted(p.rglob('*'))
               if f.is_file() and f.suffix in ('.json','.safetensors','.txt','.model','.jinja','.bin')}
        require(any(k.endswith(('.safetensors','.bin')) for k in files),'missing weights '+key)
        flow.fixed(c.out/(key+'-files.json'),files)
    return flow

def match_audit(p):
    from saca_data import compare_archive
    src=p.resolve(strict=True)
    require(src.name.startswith('round') and src.parent.name in ('formal03','formal04')
            and src.parent.parent==c.out.parent, 'expected an archived F04 round')
    dst=c.out/'audit-only'/src.parent.name/src.name
    record=c.read(dst/'comparison.json')
    require(record==compare_archive(src,dst,c.config['saca']), 'stale matched audit')
    return record

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['audit','prepare','train'])
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--fresh',action='store_true',help='Collect the first round from the frozen initial policy')
    parser.add_argument('--rank',type=int,choices=range(4))
    parser.add_argument('--reuse-first',action='store_true')
    args=parser.parse_args()
    require(args.fresh == (args.archive is None), 'choose --fresh or --archive DIR')
    require(not args.fresh or (args.task!='audit' and not args.reuse_first), 'fresh mode cannot reuse an archive')
    require(not args.reuse_first or args.task!='audit','reuse_first is for prepare/train only')
    with (c.root/'entry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        flow=preflight()
        flow.fixed(c.out/'input-mode.json',dict(fresh=args.fresh,archive=str(args.archive) if args.archive else None,reuse=args.reuse_first))
        if args.task=='audit':
            require(args.rank is not None,'specify the idle GPU index')
            subprocess.run([sys.executable,'-Bu',str(c.code/'saca_jobs.py'),'archive',
                            str(args.archive),str(args.rank)],check=True)
            print(match_audit(args.archive)['counts'])
            return
        if args.reuse_first:
            import saca_first
            require(args.archive.resolve(strict=True)==c.out.parent/'formal03/round1','only matched F03 first round')
        elif not args.fresh:
            report=match_audit(args.archive)
            flow.fixed(c.out/'matched-audit.json',report)
        if args.task=='prepare':
            for i in range(1,4):
                key='round%d'%i
                src=Path(os.environ['NAV2_RL_INPUTS'])/'pools'/(key+'.json.gz')
                require(digest(src)==c.config[key], 'route pool changed')
                target=c.root/'pools'/src.name
                if not target.exists():
                    c.save(target,src.read_bytes())
                require(digest(target)==c.config[key], 'route pool mismatch')
            for script,python,env in [('paths.py',os.environ['NAV2_SIM_PYTHON'],c.sim_env()),
                                      ('sft.py',sys.executable,os.environ)]:
                subprocess.run([python,'-Bu',str(c.code/script)],env=env,check=True)
            import json,gzip
            for i in (1,2,3):
                for key in ['eligible','replay']:
                    table=Path(os.environ['NAV2_RL_INPUTS'])/key/f'round{i}.jsonl.gz'
                    with gzip.open(table,'rt') as rows:
                        require(c.read(c.out/f'{key}{i}.json')==[json.loads(row) for row in rows],key+' mismatch')
            flow.check()
            subprocess.run([sys.executable,'-Bu',str(c.code/'precheck.py')],check=True)
            if args.reuse_first:
                saca_first.prepare(args.archive)
            flow.fixed(c.root/'verified-backend.json',c.read(c.out/'backend.json'))
            print('Preflight complete. No training started.')
            return
        require((c.root/'verified-backend.json').is_file(),'prepare first')
        require(c.read(c.out/'navcheck.json')['failed']==[], 'training scene audit failed')
        require(c.read(c.out/'replay-check.json')['files']==[
            digest(c.out/('replay%d.json'%i)) for i in range(1,4)], 'replay changed')
        require(args.reuse_first==(c.work/'matched-source.json').exists(),'first-round mode changed')
        if args.reuse_first:
            require(saca_first.verify(args.archive)==c.read(c.work/'matched-source.json'),'old source changed')
        flow.sequence()

if __name__=='__main__':
    main()
