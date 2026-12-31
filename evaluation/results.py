"""A partial run cannot publish the full-set score."""
import json,os,io,csv,math
from pathlib import Path
import trace_check
from data import panel
def save(p,data):
    tmp=p.with_name('.'+p.name+'.'+str(os.getpid())+'.tmp')
    body=data if isinstance(data,bytes) else (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    with tmp.open('wb') as f:
        f.write(body); f.flush(); os.fsync(f.fileno())
    if tmp.read_bytes()!=body:raise IOError(tmp)
    tmp.replace(p)

def verified(path, run_id):
    r=json.loads(path.read_bytes())
    k=r['scene'],r['episode_id']
    if path.stem!='_'.join(k) or (run_id is not None and r.get('run_id')!=run_id):
        raise ValueError('Wrong episode or checkpoint '+str(path))
    assert all(t['num_images']==min(8,4*i or 1)+1 for i,t in enumerate(r['trace']))
    r['motion']=''.join('SFLR'[v] for t in r['trace'] for v in t['executed'])
    r['forward_steps']=r['motion'].count('F')
    return k,trace_check.check(r)

def stats(rows):
    d=trace_check.stats(rows)
    n=sum(r['forward_steps'] for r in rows)
    d.update(early=sum(r['stopped'] and r['first_entry'] is None for r in rows),
             late=sum(r['stopped'] and r['first_entry'] is not None and not r['success'] for r in rows),
             collisions=sum(r['collisions'] for r in rows),forward=n,
             collisions_per_100F=100*sum(r['collisions'] for r in rows)/n if n else None,
             blocked_per_100F=100*sum(r['blocked_forward_steps'] for r in rows)/n if n else None)
    return d

def read_rows(root,run_id,keys):
    if not __debug__:raise RuntimeError('Remove -O / PYTHONOPTIMIZE to enable validation')
    expected=set(keys);rows={}
    for p in (root/'episodes').glob('*.json'):
        k,row=verified(p,run_id)
        if k in rows or k not in expected:raise ValueError('Duplicate or unexpected route '+str(k))
        rows[k]=row
    return rows

def aggregate(rows,keys,traj):
    if set(keys)!=set(rows) or len(keys)!=len(rows):
        raise ValueError(f"Missing {len(set(keys)-set(rows))} episodes, resume before scoring")
    full=set(keys)
    groups={'overall':full}
    if len(full)==1839:
        selected=set(panel(128));matched=set(panel(640))
        paths={traj[k] for k in selected}
        groups.update(matched128=selected,outside128=full-selected,matched640=matched,
                      outside640=full-matched,outside_selection_paths={k for k in full if traj[k] not in paths})
    return dict(scores={k:stats([rows[x] for x in sorted(v)]) for k,v in groups.items()},
                scenes={s:stats([rows[x] for x in keys if x[0]==s]) for s in sorted({k[0] for k in full})})

def finish(root,info,keys,traj):
    rows=read_rows(root,info['run_id'],keys)
    result=aggregate(rows,keys,traj)
    result.update(protocol=info,complete=True)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[keys[0]]))
    writer.writeheader();writer.writerows(rows[k] for k in keys)
    save(root/'episodes.csv',buf.getvalue().encode())
    save(root/'summary.json',result)
    m=result['scores']['overall']
    print(f"{info['mode']} step {info['update']}  {m['successes']}/{m['n']}  SR {m['sr']:.2%}  SPL {m['spl']:.2%}  OS {m['os']:.2%}  NE {m['ne_m']:.3f} m",flush=True)
    print(root/'summary.json',flush=True)
