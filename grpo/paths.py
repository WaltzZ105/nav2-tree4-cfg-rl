from common import *
import gzip,numpy as np,habitat_sim as h,math
def run():
    eps=[]
    for r in range(1,4):
        f=root/'pools'/f'round{r}.json.gz'
        assert digest(f)==config[f'round{r}']
        rows=json.loads(gzip.decompress(f.read_bytes()))
        assert len(rows)==2004
        from clean import select
        rows=select(r,rows)
        store(out/f'eligible{r}.json',rows)
        eps.extend((r,j,v) for j,v in enumerate(rows))
        dest=out/'pools'/f.name
        if not dest.exists():save(dest,f.read_bytes())
        assert digest(dest)==digest(f)
    assert len(set(e['id'] for i,j,e in eps))==len(eps)==5820
    assert not {e['id'] for i,j,e in eps}.intersection(set(config['exclude']))
    bad=[];versions={}
    for sc in sorted({e['sc'] for i,j,e in eps}):
        pf=h.PathFinder()
        mesh=scenes/sc/(sc+'.navmesh')
        pf.load_nav_mesh(str(mesh))
        assert pf.is_loaded
        versions[sc]=dict(navmesh=digest(mesh),glb=digest(mesh.with_suffix('.glb')))
        for i,j,e in eps:
            if e['sc']!=sc:continue
            path=h.ShortestPath()
            path.requested_start=np.asarray(e['p'],dtype='f')
            path.requested_end=np.asarray(e['goal'],dtype='f')
            if not pf.find_path(path) or not math.isfinite(path.geodesic_distance) or path.geodesic_distance<=0:bad.append((i,j,e['id']))
    store(out/'navcheck.json',dict(checked=len(eps),scenes=versions,failed=bad,stamp=now()))
    print('checked',len(eps),'bad',len(bad),bad[:40],flush=True)
    assert not bad
if __name__=='__main__':run()
