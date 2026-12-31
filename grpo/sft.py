from common import *
from training.tree4_labels import LabelReader
from training.memory import prefixes, messages
from PIL import Image
from functools import lru_cache
import random
tree=P(os.environ['NAV2_DATA'])/'nav2-tree4-20261220-r2'
rgb=P(os.environ['NAV2_DATA'])/'nav2-simplevln-tree4-prep-1220/observations/rgb'
reader=LabelReader(tree)
@lru_cache(maxsize=5)
def traces(f):
    return {x['i']:x for x in read(f)}
def get(idx):
    row=reader.row(idx)
    i=row['geometry_id']
    trace=traces((tree/row['archive']).with_name('traces.json'))[i]
    h=trace['nodes'][row['node_id']][0]
    assert row['instruction_index'] in trace['episodes'] and len(h)==row['tick']
    assert row['history_action_ids']==['SFLR'.index(c) for c in h[-16:]]
    paths=[rgb/('g%05d'%i)/(sha(x.encode('ascii'))[:32]+'.jpg') for x in prefixes(h)]
    labels=reader(idx)
    return row,paths,labels
def example(net,record):
    from training.cfg import null_messages
    row,paths,labels=get(record['idx'])
    assert [digest(f) for f in paths]==record['sha'] and row['sample_id']==record['sample']
    ims=[]
    for p in paths:
        with Image.open(p) as im:ims.append(im.convert('RGB'))
    prompt=null_messages(len(ims)) if record['drop'] else messages(row['instruction'],len(ims))
    c,z,_=net.encode(dict(images=ims,messages=prompt))
    return {'c':{k:v.cpu() for k,v in c.items()},'z':z.cpu(),'labels':labels}
def rows(which=rd):
    assert which in (1,2,3)
    cache=out/('replay%d.json'%which)
    if cache.is_file():
        s=read(cache)
        assert len(s)==10240 and len({z['idx'] for z in s})==len(s) and sum(a['drop'] for a in s)==1024
        return s
    assert int(reader.ends[-1])==2892312
    ids=random.Random(20261230+71).sample(range(2892312),30720)[(which-1)*10240:which*10240]
    rng=random.Random(20261230+which*1000+71)
    nulls=set(rng.sample(range(10240),1024))
    result=[None]*10240
    for j,(a,idx) in enumerate(sorted(enumerate(ids),key=lambda x:x[1])):
        row,paths,labels=get(idx)
        result[a]=dict(idx=idx,sample=row['sample_id'],task=row['alignment_task'],geometry=row['geometry_id'],node=row['node_id'],
                       n=int(labels['mask'].sum()),drop=a in nulls,sha=[digest(p) for p in paths])
        if j%1024==0:print('replay_verified',which,j,flush=True)
    assert len({r['sample'] for r in result})==10240
    store(cache,result)
    return result
if __name__=='__main__':
    full=[]
    for r in range(1,4):
        s=rows(r);full.extend(s)
        print('verified',r,len(s),len({x['task'] for x in s}),sum(x['drop'] for x in s),flush=True)
    assert len({x['idx'] for x in full})==30720
    store(out/'replay-check.json',dict(samples=len(full),instructions=len(set(x['task'] for x in full)),pool=2892312,
           files=[digest(out/f'replay{i}.json') for i in range(1,4)],tree=digest(tree/'reader_protocol.json')))
