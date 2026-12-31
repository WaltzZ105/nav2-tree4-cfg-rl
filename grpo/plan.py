"""Prepare 160 full batches from verified complete groups, sampled without replacement."""
from common import *
import random,statistics,math,sft
def summary(a):
    x=a['summary'];f=sum(s['action']=='F' for s in a['steps'])
    severe=x['collisions']>=10 and x['collisions']*2>=f
    progress=(x['initial']-x['distance'])/x['initial']
    reward=2*int(x['success'])+x['spl']+.5*progress-.5*int(severe or x['termination']=='stalled')
    return dict(x,progress=progress,reward=reward,severe=severe)
def group(folder):
    receipt=read(folder/'COMPLETE.json')
    group_id=read(folder/'episode.json')['id']
    paths=[folder/('w%.1f'%w) for w in weights]
    batch=[]
    for w,p in zip(weights,paths):
        assert receipt[str(w)]==digest(p/'trace.json')
        x=read(p/'trace.json')
        assert x['summary']['w']==w and x['summary']['decisions']==len(x['decisions'])>0
        assert x['summary']['steps']==len(x['steps'])<=400
        assert x['summary']['success']==(x['summary']['termination']=='STOP' and x['summary']['distance']<3)
        for i,d in enumerate(x['decisions']):
            assert d['w']==w and d['group']==group_id and d['tick']==d['t']==4*i
            assert not d['greedy'] and abs(d['grid_lp']+d['cmd_lp']-d['logp'])<1e-4
            actions=''.join(m['action'] for m in x['steps'][4*i:4*i+4])
            assert d['chosen'].startswith(actions)
        batch.append(x)
    rr=list(map(summary,batch));wins=sum(r['success'] for r in rr)
    spread=lambda k:max(r[k] for r in rr)-min(r[k] for r in rr)
    keep=not ((wins==4 and spread('spl')<.05) or (wins==0 and spread('progress')<.1))
    rewards=[r['reward'] for r in rr];mean=statistics.mean(rewards);sd=statistics.pstdev(rewards)
    rows=[]
    for x,p,r in zip(batch,paths,rr):
        kl=[d['kl'] for d in x['decisions']]
        adv=(r['reward']-mean)/(sd+1e-6)
        r['advantage']=adv
        for d in x['decisions']:
            weight=1+(d['kl']-min(kl))/(max(kl)-min(kl)+1e-8)
            rows.append(dict(group=group_id,w=d['w'],tick=d['tick'],path=str(p/('cache/%03d.pt'%d['tick'])),
                    query=d['query'],action=d['class_id'],logp=d['logp'],sha=d['cache_sha'],adv=adv*weight,kl=d['kl'],weight=weight))
    return dict(group=group_id,keep=keep,count=len(rows),rollouts=rr,checksums=receipt),rows if keep else []
def plan(n):
    rng=random.Random(seed)
    groups=[];rows=[]
    import routing
    source=read(work/'episodes.json')
    slots=routing.choose(n)
    pool=[source[i] for i in slots]
    for idx in range(n):
        g,r=group(work/'groups'/('%03d'%idx));groups.append(g);rows.extend(r)
    store(work/f'groups-{n}.json',groups)
    event('rewards',groups=n,kept=sum(g['keep'] for g in groups),decisions=len(rows))
    if len(rows)<40960 or sum(g["keep"] for g in groups)<350:sys.exit(75)
    rng.shuffle(rows)
    s=sft.rows()
    assert len(s)==10240 and sum(e['drop'] for e in s)==1024
    assert all(sum(e['n'] for e in s[i:i+64])>0 for i in range(0,len(s),64))
    assert all(math.isfinite(r['adv']) and math.isfinite(r['logp']) for r in rows)
    for i in range(n):
        assert groups[i]['group']==pool[i]['id']
    assert len(set(r['path'] for r in rows[:40960]))==40960
    assert not (work/'schedule.json').exists()
    store(work/'schedule.json',dict(parent=expected,seed=seed,slots=digest(work/'slots.json'),rl=rows[:40960],sft=s,available=len(rows),groups=n,
          updates=160,micro=80,dp=4,accumulation=1,batch=320,lr=6e-7,clip=.2,sft_coeff=.2,alpha=1.,
          sft_pool=2892312,tree=digest(sft.tree/'reader_protocol.json'),episode_hash=digest(work/'episodes.json'),
          policy='CFG both branches, T=.25 over all 512 cells and all 121 legal actions, conditional action branch'))
    event('planned',rl=40960,sft=len(s),sft_instructions=len({a['task'] for a in s}),sft_null=sum(a['drop'] for a in s),
          group_count=len({a['group'] for a in rows[:40960]}),sha=digest(work/'schedule.json'))
if __name__=='__main__':plan(int(sys.argv[1]))
