"""A800 recovery source and path bindings. No extra model inputs."""
from pathlib import Path
from functools import lru_cache
import json,hashlib
import os
D=Path(__file__).resolve().parent
DATA=Path(os.environ.get("NAV2_DATA","data")).resolve()
P=DATA/Path('nav2-simplevln-tree4-prep-1220')
R=DATA/Path('nav2-tree4-recovery-1221')
T=DATA/Path('nav2-tree4-20261220-r2')
RGB0=P/'observations'
NEW=DATA/Path('nav2-sv-rec81712-1225/observations')
N=2892312
M=81712
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as s:
  for x in iter(lambda:s.read(4194304),b''):h.update(x)
 return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def key(i,h):return 'g%05d/%s.jpg'%(i,hashlib.sha256(h.encode('ascii')).hexdigest()[:32])
def rgb_path(name):
 p=NEW/'rgb'/name
 return p if p.is_file() else RGB0/'rgb'/name
def put(p,data):
 p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_suffix(p.suffix+'.part')
 tmp.write_bytes(data if isinstance(data,bytes) else json.dumps(data,separators=(',',':')).encode())
 tmp.replace(p)
@lru_cache(None)
def sources():
 assert sha(R/'mixed.json')=='b8f3350136c0aff4c20d313a6ce664f890cffd43e1441646cfa658ad1b8d859c'
 src=read(R/'mixed.json')['train_sources']
 assert len(src)==28 and sum(s['count'] for s in src[:12])==N and sum(s['count'] for s in src[12:])==M
 return src
@lru_cache(None)
def plans():
 assert sha(R/'plans.json')=='fd53680f5d95226d2cc3ddbbcd94d84568e210c7db9ad0753f3db3f5edd491f4'
 p=read(R/'plans.json')
 out={(o['i'],o['t']):o for o in p}
 assert len(out)==len(p)==11102
 return out
def history(row):
 i=row['geometry_id'];s=row['tick'];t=row['rec_start']
 o=plans()[i,t];a=o['prefix']+o['error']+o['recover'];h=a[:s]
 assert t<=s<len(a)==t+o['n'] and s%4==0 and o['prefix']==o['seq'][:o['j']]
 assert o['j']+len(o['error'])==t and row['rec_n']==o['n']
 assert row['node_id']==1000000+t*10+(s-t)//4 and row['instruction_index'] in o['episodes']
 assert row['history_action_ids']==['SFLR'.index(c) for c in h[-16:]]
 assert len(row['branches'])==1 and row['branches'][0]['actions']==a[s:s+4]
 stem=f'recovery/g{i:05d}/t{t:03d}/s{s:03d}'
 assert row['rgb_ref']['member']==stem+'.jpg' and row['labels_ref']['member']==stem+'.npz'
 return h
