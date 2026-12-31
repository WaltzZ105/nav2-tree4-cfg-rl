"""Habitat worker. Only read source rollouts. No policy or model import in this interpreter."""
import os, sys, json
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import habitat_sim as hs
import simulator
from common import scenes, read
from saca_rules import CODES, WS, require

def expert(ep,trace,cut,mesh):
    # Stage the checked D14 label reader beside this module. Never synthesize a positive
    # from the four consecutive *online* oracle actions on a divergent path.
    os.environ['TREE4_ROOT']=str(mesh.parent)
    import label as tree
    tree.b.setup()
    try:
        require(tree.b.nav.load_nav_mesh(str(mesh)), 'training navmesh unavailable')
        require(tuple(tree.tl.CODES)==CODES,'incompatible four-step codes')
        oracle=tree.Oracle(tree.b.sim,ep)
        wp=1
        for state in trace['states'][:cut+1]:
            wp=oracle.advance(wp,state[:3])
        target=dict(t=cut,w=trace['summary']['w'],group=ep['id'],pairs=[],waypoint=wp)
        try:
            _,item=tree.row(dict(t=cut,wp=wp,frames=tree.history(cut)),ep,
                            trace['states'][cut],Counter())
        except (hs.errors.GreedyFollowerError,ValueError) as e:
            target['rejected']=type(e).__name__+' '+str(e)[:120]
            return target
        target['pairs']=[[int(q),CODES.index(word)] for q,word in item['peaks'].items()]
        target['words']=list(item['peaks'].values())
        require(item['teacher'] in target['words'], 'missing teacher')
        return target
    finally:
        tree.b.sim.close()

def render(folder,dest,ep,scene):
    simulator.scene=scene
    simulator.episode=ep
    with hs.Simulator(simulator.configure()) as sim:
        ag=sim.get_agent(0)
        for j,w in enumerate(WS):
            trace=read(folder/('w%.1f'%w)/'trace.json')
            for t in range(len(trace['steps'])):
                p=trace['states'][t]
                state=hs.AgentState()
                state.position=np.array(p[:3],dtype='f')
                state.rotation=hs.utils.common.quat_from_coeffs(np.array(p[3:],dtype='f'))
                ag.set_state(state)
                require(abs(simulator.dist(sim.pathfinder,p[:3])-trace['distances'][t])<.001,
                        'rendered scene does not match rollout')
                # capture only writes black-frame reports under the temporary destination
                rgb=simulator.capture(sim,dest/'frame',t)
                Image.fromarray(rgb).save(dest/('%d-%03d.png'%(j,t)),compress_level=1)

if __name__=='__main__':
    mode,src,dst=sys.argv[1:4]
    folder,dest=Path(src),Path(dst)
    ep=read(folder/'episode.json')
    require(ep['id'].split('/')[1]=='train' and ep['sc'].isalnum(), 'training scenes only')
    scene=scenes/ep['sc']/(ep['sc']+'.glb')
    if mode=='frames':
        render(folder,dest,ep,scene)
    elif mode=='expert':
        j,t=map(int,sys.argv[4:6])
        tr=read(folder/('w%.1f'%WS[j])/'trace.json')
        result=expert(ep,tr,t,scene.with_suffix('.navmesh'))
        (dest/'expert.json').write_text(json.dumps(result,allow_nan=False))
    else:
        raise ValueError(mode)
