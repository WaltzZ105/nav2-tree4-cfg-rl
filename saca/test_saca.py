import json, tempfile, unittest, sys, runpy
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from saca_rules import (CODES,WS,PAPER,route,audit,signals,verify_repair,validate,lcs)
from saca_data import (load_group,checked,training_group,compare_archive,attempt_path,digest)
from saca_jobs import run_repairs, score_group
from saca_pgsa import parse_landmarks,landmarks_from_text
import build

def trace(j,success=False,name='R2R/train/1'):
    # Two complete forward blocks, then a STOP or left turn + STOP.
    words=['FFFF','FFFF','LSSS' if success else 'SSSS']
    seq=''.join(words).rstrip('S')+'S'
    ds=[dict(w=WS[j],group=name,t=4*i,tick=4*i,class_id=CODES.index(word),
             query=4,chosen=word,greedy=False,grid_lp=-2.,cmd_lp=-1.,logp=-3.,
             cache_sha='fixture-%d-%d'%(i,j)) for i,word in enumerate(words)]
    dist=[10.-.25*t for t in range(len(seq)-1)]+[1.5 if success else 7.]
    return dict(summary=dict(w=WS[j],success=success,termination='STOP',steps=len(seq),
                 decisions=len(ds),distance=dist[-1]),distances=dist,
                 states=[[.25*t,0,0,0,0,0,1] for t in range(len(seq))],
                 decisions=ds,steps=[dict(action=a) for a in seq])

def fixtures(wins=(0,),divs=(7,6,3,2)):
    ts=[trace(i,i in wins) for i in range(4)]
    aa=[audit(['door'],len(tr['steps']),lambda t,l:(.6,.9,.9,.8)
              if t<divs[j] else (.4,.1,0,0)) for j,tr in enumerate(ts)]
    return ts,aa

def write(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(obj,allow_nan=False))

def group(source,results,ts,aa,guard=False):
    cfg=dict(stage=3,m=2,guard=guard,paper=PAPER)
    src,dst=source/'groups/000',results/'000'
    e=ts[0]['decisions'][0]['group']
    write(src/'episode.json',{'id':e})
    receipt={}
    for tr,w in zip(ts,WS):
        f=src/('w%.1f'%w)/'trace.json'
        write(f,tr)
        receipt[str(w)]=digest(f)
    write(src/'COMPLETE.json',receipt)
    key=load_group(src)[2]
    plan=route(ts,aa,3,2)
    teacher=None
    if plan['anchor'] is not None:
        j=plan['anchor']
        teacher=dict(t=plan['cuts'][j],group=e,w=WS[j],pairs=[[7,1],[9,2]])
    write(dst/'scores.json',dict(settings=cfg,input=key,plan=plan,teacher=teacher,
                                 landmarks=['door'],audit=aa))
    write(dst/'verified.json',dict(sha=digest(dst/'scores.json')))
    return src,dst,cfg

class Rules(unittest.TestCase):
    def test_model_parse(self):
        self.assertEqual(landmarks_from_text('["turn","Go","door","left door","there"]'),['door','left door'])
        self.assertEqual(landmarks_from_text('["desk","chair", "hallw'),['desk','chair'])
        with self.assertRaises(ValueError):landmarks_from_text('["right", "turn", "left"]')

    def test_landmarks(self):
        self.assertEqual(parse_landmarks('["door", "hall"]'),['door','hall'])
        for txt in ('[]','[null]','go'):
            with self.assertRaises(ValueError):
                parse_landmarks(txt)
        seen=[]
        def spy(t,li):
            seen.append(li)
            return (.5,.8,.5,.5) if t!=2 else (0,.29,1.,1.)
        x=audit(['sofa','door'],5,spy)
        self.assertEqual(seen,['sofa','sofa','door','door','door'])
        self.assertEqual((x['div'],x['cut']),(2,0))
        self.assertEqual(x['points'][2]['score'],0)
        self.assertAlmostEqual(x['process'],4*(.15+.24+.1-.2)/5)
        with self.assertRaises(ValueError):
            audit(['x'],1,lambda t,l:(float('nan'),0,0,0))

    def test_mixed_rule_and_conflicting_feedback(self):
        ts,aa=fixtures()
        p=route(ts,aa,3,2)
        self.assertEqual(p['repairs'],[1])
        self.assertEqual(p['cuts'][1],4)
        self.assertEqual(route(ts,aa,2,1)['repairs'],[])
        self.assertTrue(all(r['adv']==0 for r in signals(ts,p,guard=True) if r['tick']==0))
        self.assertEqual(sum(r['shared_conflict'] for r in signals(ts,p)),8)
        self.assertEqual(route(fixtures((0,1,2,3))[0],fixtures((0,1,2,3))[1],3,2)['adv'],[0]*4)

    def test_all_failed(self):
        ts,aa=fixtures(())
        p=route(ts,aa,2,2)
        self.assertEqual(p['anchor'],0)
        self.assertEqual(len(p['negatives']),2)
        self.assertGreater(p['adv'][0],0)
        self.assertEqual(p['repairs'],[])
        teacher=dict(t=4,w=.5,group='R2R/train/1',pairs=[[5,1],[2,2]])
        rr=signals(ts,p,teacher,True)
        self.assertTrue(rr[0]['align'])
        self.assertEqual([r['tick'] for r in rr if r['positive']],[4])
        self.assertEqual(rr[1]['adv'],0)
        self.assertFalse(any(r['bad_stop'] and (r['adv']>0 or r['align']) for r in rr))
        # Same legal four-step word, different heatmap peak.
        teacher['pairs'].append([99,0])
        self.assertFalse(signals(ts,p,teacher)[1]['positive'])
        with self.assertRaises(ValueError):route(ts,aa,2,None)
        self.assertEqual(route(ts,aa,1,None)['anchor'],None)
        self.assertAlmostEqual(lcs('FFLF','FFRF'),.75)

    def test_same_start_required(self):
        ts,aa=fixtures()
        ts[1]['states'][0][-1]=-1.
        route(ts,aa,1,None) # q and -q represent the same rotation
        ts[1]['states'][0][0]+=.1
        with self.assertRaisesRegex(ValueError,'start pose'):
            route(ts,aa,1,None)

    def test_margins_and_no_divergence(self):
        ts,aa=fixtures((),(10,10,10,10))
        self.assertTrue(all(a['div'] is None for a in aa))
        aa[0]['process']+=.02
        p=route(ts,aa,2,1)
        self.assertAlmostEqual(p['adv'][0],.5,places=3)
        self.assertAlmostEqual(p['adv'][p['negatives'][0]],-.25,places=3)
        self.assertFalse(any(r['bad_stop'] and r['align'] for r in signals(ts,p)))

    def test_repair_and_original_trace_checks(self):
        a,b=trace(1),trace(1,True)
        self.assertTrue(verify_repair(a,b,4))
        b['states'][4][0]+=.1
        with self.assertRaises(ValueError):verify_repair(a,b,4)
        with self.assertRaises(ValueError):verify_repair(a,trace(2),4)
        with self.assertRaises(ValueError):verify_repair(a,trace(1),2)
        a['decisions'][0]['chosen']='LLLL'
        with self.assertRaises(ValueError):validate(a,'R2R/train/1',1.)

class IO(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source=Path(tmp.name)/'archive'
        self.results=Path(tmp.name)/'scores'

    def test_matched_offline(self):
        ts,aa=fixtures(())
        src,dst,cfg=group(self.source,self.results,ts,aa,True)
        rl=[dict(group=d['group'],w=d['w'],tick=d['t'],adv=1. if j==0 else -1.,
                 query=d['query'],action=d['class_id'],sha=d['cache_sha'])
               for j,tr in enumerate(ts) for d in tr['decisions']]
        write(self.source/'schedule.json',dict(rl=rl,groups=1))
        cnt=compare_archive(self.source,self.results,cfg)['counts']
        self.assertEqual((cnt['matched'],cnt['old_failed_positive_stop'],cnt['old_initial_conflict']),(12,1,1))
        self.assertEqual((cnt.get('new_pre_kl_failed_positive_stop',0),cnt['new_pre_kl_initial_conflict']),(0,0))
        self.assertEqual(cnt['correct'],1)
        self.assertEqual((cnt['first_frame_divergence'],cnt['first_block_divergence'],cnt['trajectories']),(0,2,4))
        write(self.source/'schedule.sha.json',{'sha':'stale'})
        with self.assertRaises(ValueError):compare_archive(self.source,self.results,cfg)
        write(self.source/'schedule.sha.json',{'sha':digest(self.source/'schedule.json')})
        with self.assertRaises(ValueError):checked(src,dst,dict(cfg,m=1))
        (src/'w0.5/trace.json').write_text('{}')
        with self.assertRaises(ValueError):checked(src,dst,cfg)

    def test_only_successful_suffix(self):
        for success_at in (1,None):
            with self.subTest(attempt=success_at):
                src,dst,cfg=group(self.source,self.results/str(success_at),*fixtures())
                seen=[]
                def retry(job,original,cut,num):
                    seen.append(num)
                    tr=trace(1,num==success_at)
                    f=job/'w1.0/trace.json'
                    write(f,tr)
                    write(job/'COMPLETE.json',{'1.0':digest(f)})
                run_repairs(src,dst,cfg,retry)
                run_repairs(src,dst,cfg,retry)
                r,rows=training_group(src,dst,cfg)
                self.assertEqual(seen,[0,1] if success_at else [0,1,2])
                self.assertEqual([a['tick'] for a in rows if a['repair']],[4,8] if success_at else [])
                self.assertTrue(all(a['adv']==0 for a in rows if a['repair']))
                self.assertEqual(r['count'],len(rows))
                self.assertEqual(len(set(a['path'] for a in rows)),len(rows))

    def test_worker_from_observations(self):
        import os
        from PIL import Image
        src,_,cfg=group(self.source,self.results,*fixtures(()))
        ep=dict(id='R2R/train/1',instruction='Walk to the door.')
        write(src/'episode.json',ep)
        out=self.results/'worker'
        common=SimpleNamespace(code=self.results,root=self.results,read=lambda p:json.loads(p.read_bytes()),
                sim_env=lambda:{},store=write,digest=digest)
        def fake_render(args,**kwargs):
            mode=args[3]
            folder=Path(args[5])
            if mode=='frames':
                for j,limit in enumerate([7,6,3,2]):
                    for t in range(9):
                        Image.new('RGB',(3,3),(255 if t<limit else 0,0,0)).save(folder/('%d-%03d.png'%(j,t)))
            else:
                self.assertEqual((mode,args[6:]),('expert',['0','4']))
                write(folder/'expert.json',dict(t=4,w=.5,group=ep['id'],pairs=[[7,1],[9,2]]))
        models=SimpleNamespace(landmarks=lambda _:['door'],observe=lambda im,s:
              (.6,.9,.9,.8) if im.getpixel((0,0))[0] else (.4,.1,0,0))
        with patch.dict(sys.modules,{'common':common}),patch.dict(os.environ,{'NAV2_SIM_PYTHON':'fixture'}), \
                patch('saca_jobs.subprocess.run',side_effect=fake_render) as calls:
            score_group(src,out,cfg,models)
            score_group(src,out,cfg,models)
            self.assertEqual(calls.call_count,2)
        report,rows=training_group(src,out,cfg)
        self.assertEqual((report['anchor'],report['correct'],report['align']),(0,1,1))
        self.assertTrue(any(r['positive'] and r['tick']==4 and r['w']==.5 for r in rows))

    def test_generated_schedule(self):
        paths={k:'/fixture/'+k for k in ('qwen','clip','sam3','dino')}
        c=build.build(self.results.parent/'saca-plan',3,2,False,paths)
        events={}
        saved={}
        common=ModuleType('common')
        def fake_group(folder):
            i=int(folder.name)
            return dict(keep=True,group=i),[dict(path=f'{i}/{j}',group=i,adv=1.,logp=-1.,
                   align=False,positive=[],repair=False,bad_stop=False) for j in range(82)]
        pool=[dict(id=i) for i in range(500)]
        common.__dict__.update(work=self.results,seed=4,expected='model',read=lambda p:pool,
             config=json.loads((c/'config.json').read_text()),digest=lambda p:p.name,
             store=lambda p,v:saved.update({p.name:v}),event=lambda name,**kw:events.update({name:kw}))
        sft=SimpleNamespace(tree=self.results,rows=lambda:[dict(drop=i<1024,n=1,task=i) for i in range(10240)])
        with patch.dict(sys.modules,dict(common=common,sft=sft,routing=SimpleNamespace(choose=range))):
            fn=runpy.run_path(str(c/'plan.py'))['plan']
            fn.__globals__['group']=fake_group
            fn(500)
        s=saved['schedule.json']
        self.assertNotIn('alpha',s)
        self.assertEqual(len(s['rl'])+len(s['sft']),s['updates']*s['batch'])
        self.assertEqual(len(set(row['path'] for row in s['rl'])),40960)
        self.assertEqual(events['saca_rows']['grpo'],40960)
        self.assertEqual(s['saca'],common.config['saca'])

    def test_build_variants(self):
        paths={k:'/fixture/'+k for k in ('qwen','clip','sam3','dino')}
        for stage in (1,2,3):
            dest=self.results.parent/f'saca-run{stage}'
            c=build.build(dest,stage,2 if stage>1 else None,False,paths)
            cfg=json.loads((c/'config.json').read_bytes())
            self.assertEqual((cfg['global_batch'],cfg['micro'],cfg['dp'],cfg['rl_per_step']),(320,80,4,256))
            self.assertEqual(cfg['weights'],list(WS))
            self.assertNotIn('formal04',(c/'common.py').read_text())
            self.assertIn("saca_loss.sample",(c/'train.py').read_text())
            self.assertIn("training_group",(c/'plan.py').read_text())
            self.assertIn("for i in (1,2,3):",(c/'flow.py').read_text())
            self.assertIn("rd in (1,2,3) and label=='1.5'",(c/'validate.py').read_text())
            with self.assertRaises(ValueError):
                build.build(dest,stage,2,False,paths)
        with self.assertRaises(ValueError):
            build.build(self.results.parent/'formal04',3,2,False,paths)

try:
    import torch
    import saca_loss
except ImportError:
    torch=None

@unittest.skipUnless(torch is not None,'PyTorch unavailable')
class Training(unittest.TestCase):
    @staticmethod
    def joint(ac):
        d=torch.tensor([['FLRS'.index(c) for c in w] for w in CODES])
        return sum(ac[...,k,:].log_softmax(-1).index_select(-1,d[:,k]) for k in range(4))

    def test_original_policy_and_checkpoint(self):
        from torch.utils.checkpoint import checkpoint
        with patch.object(sys,'path',[str(build.HERE.parent/'policy'),str(build.D14)]+sys.path):
            joint=runpy.run_path(str(build.HERE.parent/'policy/training/tree4_head.py'))['joint']
        src=build.source('model.py')
        ns=dict(torch=torch,joint=joint)
        exec(src[src.index('def joint_policy('):],ns)
        torch.manual_seed(104)
        h,u,a=[torch.randn(*shape,requires_grad=True) for shape in [(1,512),(1,512),(1,512,4,4)]]
        for w in WS:
            old=ns['joint_policy'](h,u,a,w,23,8)[2]
            g,cmd=saca_loss.policy(h,u,a,w,joint)
            self.assertTrue(torch.allclose(g[23]+cmd[23,8],old,atol=1e-6,rtol=0))
        net=SimpleNamespace(run=lambda inputs,z:(h if inputs else u,a))
        ref=SimpleNamespace(run=lambda inputs,z:((h if inputs else u).detach(),a.detach()))
        record=dict(query=23,action=8,logp=old.item(),positive=[],align=False,repair=False,adv=1.,w=w)
        def calc(anchor):
            return saca_loss.sample(net,ref,record,dict(c=True,u=False,z=None),joint)+anchor*0.
        vals=checkpoint(calc,torch.zeros((),requires_grad=True),use_reentrant=True)
        self.assertAlmostEqual(vals[1].item(),1.,places=5)
        self.assertAlmostEqual(vals[-1].item(),0.,places=5)
        vals[0].backward()
        self.assertTrue(all(torch.isfinite(t.grad).all() and t.grad.abs().sum()>0 for t in (h,u,a)))

    def test_joint_and_gradients(self):
        torch.manual_seed(1)
        h,u,a=[torch.randn(*shape,requires_grad=True) for shape in [(1,512),(1,512),(1,512,4,4)]]
        cur=saca_loss.policy(h,u,a,1.5,self.joint)
        alt=saca_loss.policy(h.detach(),u.detach(),a.detach(),1.,self.joint)
        self.assertAlmostEqual(saca_loss.divergence(cur,cur).item(),0.)
        p,q=[x[0][:,None]+x[1] for x in (cur,alt)]
        self.assertAlmostEqual(saca_loss.divergence(cur,alt).item(),
                               (p.exp()*(p-q)).sum().item(),places=4)
        row=dict(query=2,action=1,positive=[[1,3],[7,4]],align=False,repair=False,
                 logp=p[2,1].item(),adv=-.5)
        loss=saca_loss.objective(row,cur,alt)
        self.assertEqual(loss[1].item(),1.)
        loss[0].backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() and x.grad.abs().sum()>0 for x in (h,u,a)))
        im=saca_loss.objective(dict(row,adv=0,positive=[],repair=True),cur,None)
        self.assertAlmostEqual(im[0].item(),-p[2,1].item(),places=4)
        with self.assertRaises(ValueError):
            saca_loss.objective(dict(row,positive=[[77,1]]),cur,alt)

    def test_generated_replay_collector(self):
        import os
        from unittest.mock import MagicMock
        with tempfile.TemporaryDirectory() as directory:
            work=Path(directory)
            dest=work/'repair'
            original=trace(2)
            original['decisions'][0].update(frames=[0,0],num_images=2)
            ep={'id':original['decisions'][0]['group']}
            events=[]
            common=ModuleType('common')
            tensors=[]
            child=MagicMock()
            child.wait.return_value=child.poll.return_value=0
            common.__dict__.update(store=write,read=lambda p:json.loads(p.read_bytes()),
                code=work,weights=WS,sp=SimpleNamespace(Popen=lambda *args,**kwargs:child),
                digest=digest,seed=123,sim_env=lambda:{},sha=build.sha,os=os,
                event=lambda name,**kw:events.append(kw),
                put_tensor=lambda p,x:tensors.append(p.name) or 'suffix')
            model=SimpleNamespace(CODES=CODES,joint_policy=lambda *args,**kw:
                (0,0,torch.tensor(-3.),torch.tensor([-1.]),torch.tensor([-2.])))
            def respond(stream,predict):
                first=predict(dict(images=[1,1]))
                self.assertNotIn('num_images',first)
                self.assertNotIn('frames',first)
                self.assertEqual(first['cache_sha'],original['decisions'][0]['cache_sha'])
                second=predict(dict(images=list(range(5))))
                self.assertEqual((second['tick'],second['w'],second['cache_sha']),(4,1.5,'suffix'))
                write(dest/'w1.5/trace.json',dict(summary={'w':1.5}))
            net=SimpleNamespace(encode=lambda x,*args:({},torch.ones(1),None),
                                run=lambda x,z:(torch.ones(1,2),torch.ones(1)))
            modules={'common':common,'routing':ModuleType('routing'),'model':model,
                     'rgb_transport':SimpleNamespace(respond=respond),
                     'training.cfg':SimpleNamespace(null_messages=lambda n:[])}
            generator=torch.Generator
            with patch.dict(sys.modules,modules),patch.dict(os.environ,{'NAV2_SIM_PYTHON':'fixture'}), \
                    patch.object(torch,'Generator',lambda **kw:generator()):
                ns={'__name__':'fixture'}
                exec(build.collect(),ns)
                ns['group_run'](net,ep,dest,repair=(original,4,0))
            self.assertEqual(tensors,['004.pt'])
            self.assertEqual(events,[dict(episode=ep['id'],mode='repair',w=1.5)])
            self.assertEqual(list(json.loads((dest/'COMPLETE.json').read_text())),['1.5'])

    def test_contrast_direction(self):
        p=torch.zeros(512,requires_grad=True)
        a=torch.zeros(512,121,requires_grad=True)
        r=dict(query=1,action=1,logp=0.,positive=[[2,2],[3,3]],align=False,adv=0.,repair=False)
        saca_loss.objective(r,(p,a),None)[0].backward()
        self.assertGreater(a.grad[1,1].item(),0)
        self.assertLess(a.grad[2,2].item(),0)
        self.assertLess(a.grad[3,3].item(),0)

if __name__=='__main__':
    unittest.main()
