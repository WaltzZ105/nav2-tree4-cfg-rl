from common import *
from flow import archive
import gzip
import sft,validate,plan
def precheck():
    check_store()
    assert digest(work/'base.json') and digest(out/'initial/nav2.pt')==initial
    assert read(work/'inputs.json')['parent_sha']==initial
    assert digest(pt)==expected and rd==1
    keys,traj=validate.bindings()
    # Import and verify the pinned Habitat/trace readers with the real simulation environment, no GPU.
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sp.run([os.environ['NAV2_SIM_PYTHON'],'-Bu',evsrc/'check_habitat.py'],cwd=evsrc,env=validate.runner_env(),check=True,timeout=240)
    sp.run([os.environ['NAV2_SIM_PYTHON'],'-Bu',evsrc/'runner.py','--help'],cwd=evsrc,env=validate.runner_env(),check=True,timeout=240)
    sys.path.insert(0,str(evsrc))
    import results
    sc=P(os.environ['NAV2_EVAL_SCENES'])
    for file0,m in read(evsrc/'assets.json').items():
        p=validate.episodes if file0=='val_unseen.json.gz' else sc/file0
        assert digest(p)==m['sha256'],p
    checks=dict(stamp=now(),eval_panel=digest(validate.panel),runner=digest(validate.runner),scorer=digest(evsrc/'results.py'),episodes=len(keys),
                train_pool=int(sft.reader.ends[-1]),manifest=digest(sft.tree/'reader_protocol.json'))
    assert checks['train_pool']==2892312
    manifest=archive(stages,'backend')
    for directory,name in [(base,'policy'),(evsrc,'eval')]:
        for f in directory.rglob('*'):
            if not f.is_file() or '__pycache__' in str(f) or f.suffix not in ('.py','.npy','.gz','.json','.yaml') and f.name!='SHA256SUMS':continue
            target=out/name/f.relative_to(directory)
            if not target.exists():save(target,f.read_bytes())
            assert digest(f)==digest(target)
    checks['training']=manifest
    store(out/'preflight.json',checks)
    print('BACKEND VERIFIED',checks,flush=True)
if __name__=='__main__':precheck()
