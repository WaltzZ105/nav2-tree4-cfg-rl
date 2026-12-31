from common import *
import math, socket, io
import numpy as np
import habitat_sim as hs
from PIL import Image
from rgb_transport import DecisionStream
from training.memory import frame_indices

def dist(nav,p):
    path=hs.ShortestPath()
    path.requested_start=np.array(p,dtype='f')
    path.requested_end=np.array(episode['goal'],dtype='f')
    if not nav.find_path(path) or not math.isfinite(path.geodesic_distance):
        raise RuntimeError('invalid geodesic distance')
    return float(path.geodesic_distance)

def pose(agent):
    s=agent.get_state()
    return s.position.tolist()+hs.utils.common.quat_to_coeffs(s.rotation).tolist()

def configure():
    cfg=hs.SimulatorConfiguration()
    cfg.scene_id=str(scene)
    cfg.enable_physics=False
    cfg.gpu_device_id=0
    cfg.create_renderer=True
    sp=hs.CameraSensorSpec()
    sp.uuid='rgb'
    sp.sensor_type=hs.SensorType.COLOR
    sp.sensor_subtype=hs.SensorSubType.PINHOLE
    sp.resolution=[480,640]
    sp.position=[0.,1.25,0.]
    sp.hfov=90
    agent=hs.agent.AgentConfiguration()
    agent.sensor_specifications=[sp]
    for action in actions.values():
        agent.action_space[action].actuation.amount=0.25 if action=='move_forward' else 15.
    return hs.Configuration(cfg,[agent])

actions={'F':'move_forward','L':'turn_left','R':'turn_right'}
def initial():
    s=hs.AgentState()
    s.position=np.array(episode['p'],dtype='f')
    s.rotation=hs.utils.common.quat_from_coeffs(episode['q'])
    return s

def capture(sim,folder,t):
    for _ in range(2):
        rgb=sim.get_sensor_observations()['rgb'][:,:,:3].copy()
        if rgb.any():
            break
    else:
        store(folder.parent/'black.json',dict(episode=episode['id'],w=folder.name,step=t,stamp=now(),reason='blank RGB twice'))
        raise ValueError('blank RGB')
    return rgb

def rollout(sim,stream,w):
    check_store()
    folder=group/('w%.1f'%w)
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    ag=sim.get_agent(0)
    ag.set_state(initial())
    ag.controls.move_filter_fn=sim.step_filter
    nav=sim.pathfinder
    states=[pose(ag)]
    assert math.dist(states[0][:3],episode['p'])<1e-4
    distances=[dist(nav,states[0][:3])]
    wire=DecisionStream(stream)
    wire.reset(capture(sim,folder,0))
    decisions=[]
    steps=[]
    length=0.
    stopped=False
    stalled=False
    while len(steps)<400 and not stopped and not stalled:
        if (root/'STOP').exists(): raise RuntimeError('pilot stopped')
        t=len(steps)
        reply=wire.ask(episode['instruction'])
        effective=min(199,t)
        ids=[t-effective+i for i in frame_indices(effective)]
        assert reply['w']==w and reply['num_images']==len(ids)
        assert reply['tick']==t and reply['group']==episode['id']
        decisions.append(dict(t=t,frames=ids,**reply))
        # Decision and lossless visual features retained. Full traces are committed at trajectory end.
        for a in reply['chosen']:
            if a=='S':
                stopped=True
                steps.append(dict(action=a,collision=False,blocked=False))
                break
            hit=bool(ag.act(actions[a]))
            states.append(pose(ag))
            delta=math.dist(states[-1][:3],states[-2][:3])
            length+=delta
            steps.append(dict(action=a,collision=hit,blocked=a=='F' and delta<1e-4))
            distances.append(dist(nav,states[-1][:3]))
            wire.observe(capture(sim,folder,len(steps)))
        stalled=not stopped and len(steps)>=32 and sum(math.dist(a[:3],b[:3]) for a,b in zip(states[-33:],states[-32:]))<.05
        if len(decisions)%8==0:store(folder/'progress.json',dict(stamp=now(),w=w,actions=len(steps),decisions=len(decisions)))
        print('w',w,'t',t,'q',reply['query'],'plan',reply['chosen'],'remaining',round(distances[-1],3))
    assert len(states)==len(steps)+1-int(stopped)
    assert len(steps)<=400 and (stopped or stalled or len(steps)==400)
    success=stopped and distances[-1]<3.
    summary=dict(w=w,steps=len(steps),decisions=len(decisions),termination='STOP' if stopped else ('stalled' if stalled else 'limit400'),
                 distance=distances[-1],initial=distances[0],minimum=min(distances),length=length,
                 success=success,oracle=min(distances)<3.,spl=int(success)*distances[0]/max(length,distances[0]),
                 collisions=sum(x['collision'] for x in steps),blocked=sum(x['blocked'] for x in steps),
                 entry=next((i for i,d in enumerate(distances) if d<3.),None))
    store(folder/'trace.json',dict(summary=summary,states=states,distances=distances,steps=steps,decisions=decisions))
    print('complete',summary)

if __name__=='__main__':
    name()
    assert hs.__version__=='0.2.4'
    group=P(sys.argv[2])
    episode=read(group/'episode.json')
    scene=scenes/episode['sc']/(episode['sc']+'.glb')
    if sys.argv[1]=='check':
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        nav=hs.PathFinder()
        nav.load_nav_mesh(str(scene.with_suffix('.navmesh')))
        assert nav.is_loaded and dist(nav,episode['p'])>0
        initial()
        configure()
        print('CPU navmesh OK',hs.__version__,episode['id'],dist(nav,episode['p']))
    else:
        assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
        with socket.socket(fileno=int(sys.argv[1])) as s, s.makefile('rwb') as io_stream:
            s.settimeout(600)
            with hs.Simulator(configure()) as sim:
                assert sim.pathfinder.is_loaded
                name()
                for w in weights:
                    rollout(sim,io_stream,w)
                    io_stream.write(b'{"close":true}\n')
                    io_stream.flush()
