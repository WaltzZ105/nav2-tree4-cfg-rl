from core import *
import tree4_labels as tl,native_tree_io as nt
from functools import lru_cache
import tarfile
b.joins=lru_cache(768)(b.joins.__wrapped__)
def reset_scene(sc):
 if b.scene!=sc:
  assert b.nav.load_nav_mesh(str(path(sc).with_suffix('.navmesh')))
  b.scene=sc
def expert(root,wp,e):
 b.ag.set_state(root,reset_sensors=False)
 h=Oracle(b.sim,e);a='';p=[root]
 for _ in range(401):
  wp,act=h.step(wp,p[-1].position)
  if act=='S':
   if wp!=h.end or b.dist(p[-1].position,h.goal)>.251:raise ValueError('badstop')
   return (a,p)
  if b.ag.act(b.NAMES[act]):raise ValueError('blocked')
  nxt=b.ag.get_state()
  if act=='F' and math.dist(nxt.position,p[-1].position)<.01:raise ValueError('stuck')
  a+=act;p.append(nxt)
 raise ValueError('teacher_limit')
def loc(a,p):
 w=a[:4];u=b.move(p[0],p[len(w)])
 if 'F' not in w:return 0.,float(15*(w.count('R')-w.count('L')))
 return math.hypot(u[0],u[2]),math.degrees(math.atan2(u[0],-u[2]))
def verify(seq,path0,e,k):
 if any(c!='F' and b.xz_distance(x.position,y.position)>.01 for c,x,y in zip(seq,path0,path0[1:])):return False
 r,angle=loc(seq,path0)
 if 'F' in seq[:4] and (abs(angle)>45.01 or r<.01):return False
 w=e['ref']
 for pos in path0:
  while k<len(w)-1 and math.dist(pos.position,w[k])<=1.801 and b.dist(pos.position,w[k])<=1.8:k+=1
  if k==len(w)-1:break
 return k==len(w)-1 and b.dist(path0[-1].position,e['goal'])<3
def encode(cand):
 occ={a[:4].ljust(4,'S'):loc(a,p) for a,p in cand}
 if len(occ)!=len(cand):return
 coded=b.targets(occ)
 if coded is None:return
 heat,idx,weights=coded
 if (weights.max(1)==0).any() or (heat.ravel()[tl.IDS]>.30).sum()!=len(idx):return
 buf=nt.encode(coded,list(occ));d=tl.decode_npz(buf);peaks=np.flatnonzero(d['heat']==1)
 words=[''.join('FLRS'[j] for j in d['action'][i].argmax(-1)) for i in peaks]
 if set(words)!=set(occ):return
 for w,loc0 in occ.items():
  rho,ang=loc0
  z=abs(np.arange(31)*.05-rho).argmin()*37+abs(np.arange(37)*5-90-ang).argmin()
  q=int(np.flatnonzero(tl.IDS==z)[0]) if z in tl.IDS else -1
  if q<0 or q not in peaks or words[list(peaks).index(q)]!=w:return
 return buf,occ,{int(j):w for j,w in zip(peaks,words)}
def row(d,e,root,c):
 pos=state(root);goal=np.array(e['goal'],dtype='f')
 base=expert(pos,d['wp'],e)
 if not verify(*base,e,d['wp']):raise ValueError('teacher_view_or_progress')
 if 'F' in base[0][:4]:
  z=b.move(base[1][0],base[1][min(4,len(base[0]))])
  if abs(complex(float(z[0]),-float(z[2]))-b.endpoint(base[0][:4])[0])>.01:raise ValueError('landing_drift')
 a,p=base
 out=encode([base])
 if out is None:raise ValueError('teacher_grid')
 chosen=[base];used=[a[:4].ljust(4,'S')]
 if len(a)>=8:
  for _,alt in b.branch(base,0,2,goal,c):
   if not verify(*alt,e,d['wp']):continue
   v=encode(chosen+[alt])
   if v is None:continue
   out=v;chosen.append(alt)
 buf,occ,peaks=out
 nt.validate_label(buf,list(occ))
 proof=[]
 for word,poses in chosen:
  n=len(word)-len(a)+8 if len(a)>=8 else len(word)
  b.ag.set_state(poses[min(4,len(word))],reset_sensors=False)
  wall=word[:4].endswith('F') and len(word)>=4 and b.ag.act(b.NAMES['F'])
  proof.append(dict(actions=word,anchor=n,end_m=b.dist(poses[-1].position,goal),blocked_after=bool(wall)))
 return buf,dict(t=d['t'],frames=d['frames'],teacher=a[:4].ljust(4,'S'),occ=occ,peaks=peaks,replays=proof)
def one(folder,dest):
 m=read(folder/'done.json');tr=(folder/'trace.json').read_bytes();assert sha(tr)==m['trace_sha']
 v=json.loads(tr);e=v['episode']
 assert m['id']==e['id'] and namekey(e)==folder.name
 rgb=(folder/'rgb.bin').read_bytes()
 assert sha(rgb)==m['rgb_sha'] and len(rgb)==sum(v['sizes'])
 assert len(v['states'])==len(v['sizes'])
 reset_scene(e['sc']);start=time.time()
 b.ag.set_state(b.state(e),reset_sensors=False)
 for i,s in enumerate(v['steps']):
  actual=pose(b.ag.get_state())
  assert math.dist(actual,v['states'][i])<.001,(i,actual,v['states'][i])
  assert s['action']==(s['oracle'] if s['expert'] else s['proposed'])
  if s['action']=='S':assert i==len(v['steps'])-1
  else:assert bool(b.ag.act(b.NAMES[s['action']]))==s['collision']
 rows=[];errors=[];c=Counter()
 buffer=io.BytesIO()
 with tarfile.open(fileobj=buffer,mode='w') as tar:
  for i,d in enumerate(v['decisions']):
   t=d['t']
   assert t==i*4 and d['frames']==history(t) and max(d['frames'])<len(v['sizes'])
   try:buf,r=row(d,e,v['states'][t],c)
   except (hs.errors.GreedyFollowerError,ValueError) as ex:
    errors.append([t,str(ex)[:100]]);continue
   r['labels_ref']=nt.member(tar,'%04d.npz'%t,buf);rows.append(r)
 payload=buffer.getvalue()
 for r in rows:
  t=r['labels_ref'];tl.decode_npz(payload[t['offset']:t['offset']+t['size']])
 stats=dict(id=e['id'],uid=folder.name,n=len(rows),raw=len(v['decisions']),multi=sum(len(r['occ'])>1 for r in rows),stop=sum('S' in r['teacher'] for r in rows),errors=dict(Counter(u for t,u in errors)),source=m['trace_sha'],rgb=m['rgb_sha'],labels=sha(payload),seconds=time.time()-start)
 payload2=raw(dict(meta=stats,rows=rows,errors=errors))
 put(dest/'labels.tar',payload);put(dest/'rows.json',payload2)
 store(dest/'verified.json',dict(**stats,rows_sha=sha(payload2)))
 return stats
if __name__=='__main__':
 b.setup()
 for f in sorted(P(sys.argv[1]).glob('*/done.json')):
  print(one(f.parent,f.parent/sys.argv[2]),flush=True)
