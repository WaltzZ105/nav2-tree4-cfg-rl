"""Verified F04 input, reusable audit files and per-decision targets. No GPU dependencies."""
import hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
from saca_rules import WS, PAPER, audit, require, route, signals, validate, verify_repair

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()

def load_group(folder):
    ep=read(folder/'episode.json')
    receipt=read(folder/'COMPLETE.json')
    require(set(receipt)==set(map(str,WS)), 'missing w')
    require(ep['id'].split('/')[1]=='train', 'non-training instruction')
    traces=[]
    for w in WS:
        path=folder/('w%.1f'%w)/'trace.json'
        require(receipt[str(w)]==digest(path), 'changed trace')
        tr=read(path)
        validate(tr,ep['id'],w)
        traces.append(tr)
    return ep,traces,dict(episode=digest(folder/'episode.json'),traces=receipt)

def proof(path):
    require(digest(path/'scores.json')==read(path/'verified.json')['sha'], 'audit digest mismatch')
    return read(path/'scores.json')

def checked(folder,path,settings):
    ep,traces,key=load_group(folder)
    obj=proof(path)
    require(obj['input']==key and obj['settings']==settings, 'stale scores')
    # Recompute every score and route from raw perception fields. Never trust externally
    # supplied credit, cut positions or teacher assignments for a different trajectory.
    audits=[]
    for tr,a in zip(traces,obj['audit']):
        def inputs(t,li):
            p=a['points'][t]
            require(obj['landmarks'][p['landmark']]==li,'landmark mismatch')
            return p['global_sim'],p['det'],p['iou'],p['local_sim']
        current=audit(obj['landmarks'],len(tr['steps']),inputs)
        require(current==a,'inconsistent score or cut')
        audits.append(a)
    plan=route(traces,audits,settings['stage'],settings['m'])
    require(plan==obj['plan'],'group routing changed')
    k=plan['anchor']
    teacher=obj['teacher']
    if k is not None and plan['cuts'][k] is not None:
        require(teacher and teacher['t']==plan['cuts'][k] and teacher['w']==WS[k]
                and teacher['group']==ep['id'] and (teacher['pairs'] or teacher.get('rejected')),
                'expert check missing')
    else:
        require(teacher is None,'spurious teacher')
    return traces,plan,signals(traces,plan,teacher,settings['guard'])

def attempt_path(path,j,num):
    return path/'repairs'/('branch-%d-try-%d'%(j,num))

def repaired(original,path,j,cut,num):
    job=attempt_path(path,j,num)
    receipt=read(job/'COMPLETE.json')
    f=job/('w%.1f'%WS[j])/'trace.json'
    require(receipt=={str(WS[j]):digest(f)},'corrupt repair')
    tr=read(f)
    ok=verify_repair(original,tr,cut)
    return job,tr,ok

def record(tr,folder,r):
    d=tr['decisions'][r['tick']//4]
    if (folder/'reused.json').exists():
        src=Path(read(folder/'reused.json')['source'])
        require(src==folder.parents[3]/'formal03/round1/groups'/folder.name and folder.parents[1].name=='round1',
                'unexpected prior cache location')
        folder=src
    cache=folder/('w%.1f'%d['w'])/('cache/%03d.pt'%r['tick'])
    return dict(r,group=d['group'],w=d['w'],path=str(cache),query=d['query'],
                action=d['class_id'],logp=d['logp'],sha=d['cache_sha'])

def training_group(folder,path,settings):
    traces,plan,signals0=checked(folder,path,settings)
    rows=[record(traces[r['branch']],folder,r) for r in signals0
          if r['adv'] or r['align'] or r['positive']]
    tries=success=0
    for j in plan['repairs']:
        cut=plan['cuts'][j]
        for n in range(PAPER['repairs']):
            job,tr,ok=repaired(traces[j],path,j,cut,n)
            tries+=1
            if not ok:
                continue
            success+=1
            for d in tr['decisions'][cut//4:]:
                rows.append(record(tr,job,dict(tick=d['t'],branch=j,adv=0.,align=False,
                           positive=[],repair=True,shared_conflict=False,bad_stop=False)))
            break
    report=dict(plan,keep=bool(rows),count=len(rows),audit_sha=digest(path/'scores.json'),
                retries=tries,repaired=success,align=sum(r['align'] for r in rows),
                correct=sum(bool(r['positive']) for r in rows),
                suffix=sum(r['repair'] for r in rows))
    return report,rows

def compare_archive(source,results,settings):
    """Matched on the old schedule, not all collected positions or a new random sample."""
    batch=read(source/'schedule.json')
    receipt=source/'schedule.sha.json'
    if receipt.exists():
        require(read(receipt)['sha']==digest(source/'schedule.json'),'old schedule changed')
    lookup={(r['group'],r['w'],r['tick']):r for r in batch['rl']}
    require(len(lookup)==len(batch['rl']), 'duplicate scheduled decisions')
    count=Counter({key:0 for key in (
        'matched','groups','all_failed','repair_requests','correct','align',
        'old_initial_conflict','new_pre_kl_initial_conflict',
        'trajectories','first_frame_divergence','first_block_divergence','no_divergence',
        'anchor_unavailable','anchor_alternative_kept','success_first_block','successes',
        'old_positive_stop','old_failed_positive_stop','old_over5m_positive_stop',
        'new_pre_kl_positive_stop','new_pre_kl_failed_positive_stop','new_pre_kl_over5m_positive_stop')})
    for i in range(batch['groups']):
        name='%03d'%i
        traces,plan,rows=checked(source/'groups'/name,results/name,settings)
        conflicts=defaultdict(list)
        covered=False
        for r in rows:
            tr=traces[r['branch']]
            d=tr['decisions'][r['tick']//4]
            prev=lookup.pop((plan['group'],d['w'],d['tick']),None)
            if prev is None:
                continue
            require((prev['query'],prev['action'],prev['sha'])==
                    (d['query'],d['class_id'],d['cache_sha']), 'different scheduled action')
            covered=True
            count['matched']+=1
            if d['tick']==0:
                conflicts[(d['query'],d['class_id'])].append((prev['adv'],r['adv']))
            if 'S' in d['chosen']:
                for label,adv in [('old',prev['adv']),('new_pre_kl',r['adv'])]:
                    if adv>0:
                        count[label+'_positive_stop']+=1
                        if r['bad_stop']:
                            count[label+'_failed_positive_stop']+=1
                            if tr['summary']['distance']>5:
                                count[label+'_over5m_positive_stop']+=1
            count['align']+=int(r['align'])
            count['correct']+=bool(r['positive'])
        if covered:
            item=proof(results/name)
            if item['teacher']:
                count['anchor_unavailable']+=not bool(item['teacher']['pairs'])
                k=plan['anchor']
                target=traces[k]['decisions'][plan['cuts'][k]//4]
                count['anchor_alternative_kept']+=target['class_id'] in {
                    pair[1] for pair in item['teacher']['pairs']}
            for a,tr in zip(item['audit'],traces):
                count['trajectories']+=1
                count['first_frame_divergence']+=a['div']==0
                count['first_block_divergence']+=a['cut']==0
                count['no_divergence']+=a['div'] is None
                count['successes']+=bool(tr['summary']['success'])
                count['success_first_block']+=tr['summary']['success'] and a['cut']==0
            count['groups']+=1
            count['all_failed']+=plan['wins']==0
            count['repair_requests']+=len(plan['repairs'])
            for idx,tag in enumerate(('old','new_pre_kl')):
                count[tag+'_initial_conflict']+=any(
                    min(x[idx] for x in pairs)<0<max(x[idx] for x in pairs)
                    for pairs in conflicts.values())
    require(not lookup,'unmatched scheduled positions')
    return dict(counts=dict(count),schedule=digest(source/'schedule.json'),settings=settings,
                measured='matched rollout advantages before reference KL, no trained SR estimate')
