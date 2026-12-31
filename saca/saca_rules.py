"""Pure functions shared by the archived-rollout audit and the training schedule."""
from collections import defaultdict
from itertools import product
from math import isfinite
from statistics import mean, pstdev

WS = (0.5, 1., 1.5, 2.)
CODES = tuple(''.join(a) for a in product('FLRS', repeat=4)
              if ''.join(a).rstrip('S').count('S') == 0)
# SACA v1, Table S2. eps inherited from F04. No default for the unpublished m.
PAPER = dict(soft=.2, hard=.25, detection=.3, weights=[.3,.3,.4], consecutive=2,
             eta=.5, repairs=3, margin=.1, shrink=.5, negative=.5, lcs=.5,
             beta=.04, align=1., correct=1., repair=1.)

def require(cond, message):
    if not cond:
        raise ValueError(message)

def validate(trace, episode, w):
    seq, ds, s = trace['steps'], trace['decisions'], trace['summary']
    acts = ''.join(x['action'] for x in seq)
    require(0 < len(seq) <= 400 and len(ds) == (len(seq)+3)//4, 'bad chunk count')
    require(all(len(p)==7 and all(isfinite(v) for v in p) for p in trace['states'])
            and all(isfinite(v) and v>=0 for v in trace['distances']), 'invalid pose/distance')
    require('S' not in acts[:-1] and s['w']==w and s['steps']==len(seq)
            and s['decisions']==len(ds), 'bad episode termination')
    require((s['termination']=='STOP')==acts.endswith('S')
            and len(trace['states'])==len(trace['distances'])==len(seq)+int(not acts.endswith('S'))
            and abs(s['distance']-trace['distances'][-1])<1e-5
            and s['success']==(acts.endswith('S') and s['distance']<3), 'bad result')
    for j,d in enumerate(ds):
        t=4*j
        require(d['t']==d['tick']==t and not d['greedy'] and d['group']==episode
                and d['w']==w and 0<=d['query']<512 and 0<=d['class_id']<121
                and CODES[d['class_id']]==d['chosen'] and d['chosen'].startswith(acts[t:t+4])
                and abs(d['grid_lp']+d['cmd_lp']-d['logp'])<1e-4, 'bad behavior policy')
    return acts

def audit(landmarks, steps, observe):
    """observe(t, landmark) -> CLIP cosine, detection probability, IoU, masked cosine.
    Observe before each executed primitive including STOP, not the unexecuted padding.
    """
    require(steps>0 and landmarks and all(isinstance(x,str) and x.strip() for x in landmarks),
            'empty landmark/trajectory')
    points=[]
    active=streak=0
    div=None
    for t in range(steps):
        g,d,iou,local=map(float,observe(t,landmarks[active]))
        require(all(isfinite(x) for x in (g,d,iou,local)) and -1<=g<=1 and -1<=local<=1
                and 0<=d<=1 and 0<=iou<=1, 'invalid PGSA inputs')
        a,b,c=PAPER['weights']
        score = a*g + (b*d+c*iou*local if d>=PAPER['detection'] else 0.)
        points.append(dict(landmark=active,global_sim=g,det=d,iou=iou,local_sim=local,score=score))
        # Eq. 3 uses strict > for a match. No divergence is T+1, not an extra training sample.
        if score<=PAPER['hard'] and div is None:
            div=t
        streak=streak+1 if score>PAPER['hard'] else 0
        if streak>=PAPER['consecutive'] and active+1<len(landmarks):
            active+=1
            streak=0
    return dict(points=points,div=div,cut=None if div is None else div//4*4,
                process=mean(max(x['score']-PAPER['soft'],0.) for x in points))

def lcs(a,b):
    """Action-level LCS normalized by longer prefix. Both empty gives no evidence."""
    dp=[0]*(len(b)+1)
    for x in a:
        prev=0
        for j,y in enumerate(b,1):
            old=dp[j]
            dp[j]=prev+1 if x==y else max(old,dp[j-1])
            prev=old
    return dp[-1]/max(1,len(a),len(b))

def zscores(xs):
    mu,sd=mean(xs),pstdev(xs)
    return [(x-mu)/(sd+1e-6) for x in xs]

def route(traces, audits, stage, m):
    """RL1 uses process ranking only where no outcomes distinguish failures.
    RL2 adds rescue, RL3 additionally requests repair of mixed-group failures.
    """
    require(stage in (1,2,3) and len(traces)==len(audits)==4, 'need four rollouts')
    require(stage==1 or (type(m) is int and 1<=m<4), 'set m explicitly in [1,3]')
    ids=[t['decisions'][0]['group'] for t in traces]
    require(len(set(ids))==1, 'group mismatch')
    acts=[validate(t,ids[0],w) for t,w in zip(traces,WS)]
    origin=traces[0]['states'][0]
    for tr in traces[1:]:
        pose=tr['states'][0]
        require(max(abs(a-b) for a,b in zip(origin[:3],pose[:3]))<1e-4
                and min(max(abs(a-sign*b) for a,b in zip(origin[3:],pose[3:])) for sign in (1,-1))<1e-4
                and abs(tr['distances'][0]-traces[0]['distances'][0])<1e-4,
                'group does not share a start pose and goal distance')
    for a,x in zip(audits,acts):
        div=a['div']
        require(len(a['points'])==len(x) and isfinite(a['process'])
                and ((div is None and a['cut'] is None) or
                     (div is not None and 0<=div<len(x) and a['cut']==div//4*4)), 'stale audit')
    wins=[int(x['summary']['success']) for x in traces]
    scores=[a['process'] for a in audits]
    plan=dict(group=ids[0],wins=sum(wins),scores=scores,anchor=None,negatives=[],
              cuts=[a['cut'] for a in audits],repairs=[],adv=[0.]*4)
    if any(wins):
        plan['adv']=zscores(wins)
        if stage==3:
            for j,a in enumerate(audits):
                # Only complete, pre-divergence blocks can be replayed without leaking a bad action.
                if not wins[j] and a['cut'] is not None and (a['div']+1)/len(acts[j])>PAPER['eta']:
                    plan['repairs'].append(j)
        return plan
    if stage==1:
        plan['adv']=zscores(scores)
        return plan
    k=max(range(4),key=lambda j:(scores[j],len(acts[j])))
    def rank(j):
        p=PAPER['lcs']
        sim=lcs(acts[k][:audits[k]['div']],acts[j][:audits[j]['div']])
        return p*sim-(1-p)*(scores[k]-scores[j])
    neg=sorted((j for j in range(4) if j!=k),key=rank,reverse=True)[:m]
    delta=scores[k]-mean(scores[j] for j in neg)
    plan.update(anchor=k,negatives=neg,margin=delta)
    sub=[k]+neg
    for j,v in zip(sub,zscores([scores[j] for j in sub])):
        if delta<PAPER['margin']:
            v*=PAPER['shrink']
        plan['adv'][j]=v if v>=0 else v*PAPER['negative']
    return plan

def signals(traces, plan, teacher=None, guard=False):
    """One record per observed block. Optional guard is a project ablation, not SACA."""
    rows=[]
    prefix=defaultdict(list)
    for j,tr in enumerate(traces):
        cut=plan['cuts'][j]
        anchor=j==plan['anchor']
        history=''
        for d in tr['decisions']:
            t=d['t']
            stop='S' in d['chosen'] and tr['summary']['termination']=='STOP'
            bad_stop=stop and not tr['summary']['success']
            align=anchor and ((cut is not None and t<cut) or
                              (cut is None and t+4<=len(tr['steps']))) and not bad_stop
            pos=[]
            if anchor and cut==t and teacher:
                require(teacher['t']==t and teacher['w']==WS[j] and teacher['group']==plan['group'],
                        'wrong teacher state')
                options=teacher['pairs']
                require(all(0<=q<512 and 0<=a<121 for q,a in options), 'bad expert pair')
                # Never contrast a code against itself (even at another grid cell).
                if d['class_id'] not in {a for _,a in options}:
                    pos=options
            record=dict(branch=j,tick=t,adv=plan['adv'][j],align=align,positive=pos,
                        repair=False,bad_stop=bad_stop,shared_conflict=False)
            # Same instruction, start, executed history, query and sampled code.
            prefix[(history,d['query'],d['class_id'])].append(record)
            history+=d['chosen']
            rows.append(record)
    for same in prefix.values():
        conflict=min(r['adv'] for r in same)<0<max(r['adv'] for r in same)
        for r in same:
            r['shared_conflict']=conflict
            if guard and (conflict or (r['adv']>0 and (r['bad_stop'] or r['positive']))):
                r['adv']=0.
    return rows

def verify_repair(source, repaired, cut):
    require(cut%4==0 and 0<=cut<len(source['steps']), 'bad repair cut')
    validate(repaired,source['decisions'][0]['group'],source['summary']['w'])
    require(repaired['steps'][:cut]==source['steps'][:cut] and
            repaired['decisions'][:cut//4]==source['decisions'][:cut//4]
            and len(repaired['steps'])>cut, 'prefix was not replayed')
    for i in range(cut+1):
        require(max(abs(x-y) for x,y in zip(source['states'][i],repaired['states'][i]))<1e-4
                and abs(source['distances'][i]-repaired['distances'][i])<1e-4,
                'simulator drift during replay')
    return bool(repaired['summary']['success'])
