from training.tree4_labels import IDS, CODES
from statistics import mean
import math

def check(r):
    before=r.pop('distances')
    trace=r.pop('trace')
    assert len(before)==r['steps'] and len(trace)==r['model_calls']
    seq=[]
    last=999
    same=0
    for i,t in enumerate(trace):
        assert (t['scene'],t['episode_id'])==(r['scene'],r['episode_id'])
        assert len(seq)==4*i and t['tick']==i and t['history_ids']==seq[-16:]
        assert 0<=t['query']<512 and IDS[t['query']]==t['peak']
        assert 0<=t['class_id']<121 and t['chosen']==CODES[t['class_id']]
        assert t['chunk']==['SFLR'.index(c) for c in t['chosen']]
        assert 0<=t['peak_score']<=1 and 0<=t['stop_score']<=1
        executed=[]
        for pred in t['chunk']:
            cur=before[len(seq)]
            assert math.isfinite(cur) and cur>=0
            same=same+1 if cur==last else 0
            last=cur
            forced=same>25
            override=forced and pred!=0
            executed.append(0 if forced else pred)
            seq.append(executed[-1])
            if seq[-1]==0 or len(seq)==400:
                assert i==len(trace)-1
                break
        assert executed==t['executed']
    stop=seq[-1]==0
    assert len(seq)==r['steps']<=400 and (stop or len(seq)==400)
    assert stop==r['stopped'] and stop!=r['truncated']
    assert r['forced_stop']==forced and r['override']==override
    assert r['turns']==sum(a in (2,3) for a in seq)
    assert 0<=r['blocked_forward_steps']<=seq.count(1) and 0<=r['collisions']<=seq.count(1)
    end=r['distance_to_goal']
    first=next((i for i,d in enumerate(before+[end]) if d<3),None)
    assert math.isfinite(end) and r['first_entry']==first
    assert r['success']==int(stop and end<3) and r['oracle_success']==int(first is not None)
    assert 0<=r['spl']<=r['success']+1e-6
    r['ffff']=sum(t['chosen']=='FFFF' for t in trace)
    return r

def stats(rows):
    n=len(rows)
    if not n:return dict(n=0)
    def total(f):return int(sum(r[f] for r in rows))
    def avg(f):return mean(r[f] for r in rows)
    ok=total('success')
    reached=total('oracle_success')
    forced_ok=sum(int(r['success']) for r in rows if r['override'])
    return dict(n=n,successes=ok,sr=ok/n,spl=avg('spl'),oracle_count=reached,os=reached/n,ne_m=avg('distance_to_goal'),
        success_given_reached=ok/reached if reached else None,arrived_but_failed=reached-ok,
        forced_triggers=total('forced_stop'),forced_overrides=total('override'),override_successes=forced_ok,
        own_stop_successes=ok-forced_ok,own_stop_count=total('stopped')-total('override'),truncated=total('truncated'),
        mean_steps=avg('steps'),mean_path_m=avg('path_length'),decisions=total('model_calls'),ffff_rate=total('ffff')/total('model_calls'),
        blocked_steps=total('blocked_forward_steps'),mean_episode_s=avg('elapsed'))

