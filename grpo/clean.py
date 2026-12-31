import json
from pathlib import Path
def select(r,pool):
    bad=json.loads(Path(__file__).with_name('exclude.json').read_text())
    assert len(bad)==45
    drop={idx:key for k,idx,key in bad if k==r}
    assert all(j%2==1 and pool[j]['id']==v for j,v in drop.items())
    assert sum(1 for i in drop if i<500)==[2,9,1][r-1]
    rxr=[v for i,v in enumerate(pool) if i%2==1 and i not in drop]
    valid=[e for pair in zip(pool[::2],rxr) for e in pair]
    assert len(valid)>=1940 and len(set(e['id'] for e in valid))==len(valid)
    assert not set(drop.values()).intersection(e['id'] for e in valid)
    return valid[:1940]
