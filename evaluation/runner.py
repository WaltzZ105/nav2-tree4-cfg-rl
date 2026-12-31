"""Habitat 0.2.4 runner. Commit the entire legal chunk before another inference."""
import argparse
import os
from rgb_transport import DecisionStream
import fcntl
import json
from pathlib import Path
import socket
import time

import habitat
import habitat_sim
from check_habitat import validate
validate("habitat-lab", habitat)
validate("habitat-sim", habitat_sim)
from habitat.config import read_write
import numpy as np
from PIL import Image
import measures
from training.tree4_labels import CODES,IDS


def run(args):
    config = habitat.get_config(str(args.config))
    with read_write(config):
        config.habitat.dataset.split = 'val_unseen'
        config.habitat.dataset.data_path = str(args.episodes)
        config.habitat.dataset.scenes_dir = str(args.scenes)
        config.habitat.environment.iterator_options.shuffle = False
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = 0
        del config.habitat.simulator.agents.main_agent.sim_sensors['depth_sensor']
    camera=config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor
    if (camera.hfov,camera.width,camera.height)!=(90,640,480) or config.habitat.simulator.turn_angle!=15 or config.habitat.simulator.forward_step_size!=0.25:
        raise ValueError('Incompatible HFOV or motion parameters')
    assert config.habitat.environment.max_episode_steps == 400
    assert config.habitat.task.measurements.success.success_distance == 3.
    env = habitat.Env(config=config)
    keys = {tuple(map(str,key)) for key in json.loads(args.panel.read_text())}
    if not keys or len(keys)<args.shards:
        raise ValueError('Need at least one episode per worker')
    episodes = [e for e in sorted(env.episodes,key=lambda e:e.scene_id)
                if (Path(e.scene_id).parent.name,str(e.episode_id)) in keys]
    if len(episodes) != len(keys):
        raise ValueError('Episode IDs differ from the selected evaluation panel')
    assert len(episodes) in (1839,4)
    # The same full-set simulation as the original baseline, scheduled as independent episodes.
    idx = {key: i for i, key in enumerate(map(tuple, json.loads(args.panel.read_text())))}
    episodes.sort(key=lambda e: idx[(Path(e.scene_id).parent.name, str(e.episode_id))])
    episodes = episodes[args.shard:] + episodes[:args.shard]
    env.current_episode = episodes[0]
    env.reset()
    distance = env.get_metrics()['distance_to_goal']
    env.step(0)
    assert env.episode_over and bool(env.get_metrics()['success'])==(distance<3.)
    for _ in range(600):
        if args.socket.is_socket():
            break
        time.sleep(1)
    else:
        raise TimeoutError('Model did not expose its socket')
    args.out.mkdir(parents=True,exist_ok=True)
    rows=args.out/'episodes'
    rows.mkdir(exist_ok=True)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
        client.connect(str(args.socket))
        with client.makefile('rwb') as stream:
            wire = DecisionStream(stream)
            for episode in episodes:

                scene = Path(episode.scene_id).parent.name
                key = [scene,str(episode.episode_id)]
                record = rows / (scene + "_" + str(episode.episode_id) + ".json")
                if record.exists():continue
                guard=record.with_suffix('.lock').open('a')
                try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    guard.close()
                    continue
                if record.exists():
                    cached = json.loads(record.read_bytes())
                    assert [cached["scene"],cached["episode_id"]] == key
                    guard.close()
                    continue
                env.current_episode = episode
                observation = env.reset()
                wire.reset(observation["rgb"])
                history = []
                collisions = 0
                first_entry = 0 if env.get_metrics()["distance_to_goal"] < 3 else None
                tick = 0
                stopped = False
                blocked = 0
                turns = 0
                unchanged=0
                last_dtg=999
                forced=False
                override=False
                path_length=0.
                trace=[]
                distances=[]
                start_time=time.monotonic()
                while not env.episode_over:
                    start = time.monotonic()
                    rgb = np.asarray(observation['rgb'])
                    assert rgb.shape==(480,640,3) and rgb.dtype==np.uint8
                    if not rgb.any():
                        with (args.out/'black.jsonl').open('a') as audit:
                            print(json.dumps(dict(scene=scene,episode_id=key[1],step=len(history),tick=tick)),file=audit)
                        Image.fromarray(rgb).save(args.out/f'black-{scene}-{key[1]}-{tick}.png')
                        raise RuntimeError("Black RGB detected. Check EGL and scene files before resuming.")
                    answer = wire.ask(episode.instruction.instruction_text)
                    assert answer["num_images"] == min(8,len(history) or 1) + 1
                    chunk = answer['chunk']
                    assert answer['peak']==int(IDS[answer['query']])
                    assert CODES[answer['class_id']]==answer['chosen']
                    assert chunk==['SFLR'.index(c) for c in answer['chosen']]
                    prior=history[-16:]
                    latency = time.monotonic()-start
                    executed = []
                    for predicted in chunk:
                        distance=env.get_metrics()["distance_to_goal"]
                        distances.append(float(distance))
                        if distance!=last_dtg:
                            last_dtg=distance
                            unchanged=0
                        else:
                            unchanged+=1
                        forced=unchanged>25 or len(history)>400
                        override=forced and predicted!=0
                        action=0 if forced else predicted
                        position = env.sim.get_agent_state().position.copy() if action==1 else None
                        observation = env.step(action)
                        if action != 0:wire.observe(observation["rgb"])
                        if position is not None:
                            path_length += float(np.linalg.norm(env.sim.get_agent_state().position-position))
                            collisions += int(env.sim.previous_step_collided)
                            blocked += int(np.linalg.norm(env.sim.get_agent_state().position-position)<1e-4)
                        turns += int(action in (2,3))
                        history.append(action)
                        executed.append(action)
                        if first_entry is None and env.get_metrics()["distance_to_goal"] < 3:first_entry=len(history)
                        if action==0:
                            stopped = True
                            break
                        if env.episode_over:
                            assert len(history)==400
                            break
                    info=dict(scene=scene,episode_id=key[1],tick=tick,history_ids=prior,executed=executed,latency_s=latency,**answer)
                    trace.append(info)
                    tick += 1
                metrics = env.get_metrics()
                row = dict(run_id=args.run_id,scene=scene,episode_id=key[1],success=float(metrics['success']),
                           spl=float(metrics['spl']),oracle_success=float(metrics['oracle_success']),
                           distance_to_goal=float(metrics['distance_to_goal']),steps=len(history),
                           stopped=stopped,truncated=not stopped,model_calls=tick,max_chunk=4,max_move=4,first_entry=first_entry,collisions=collisions,
                           blocked_forward_steps=blocked,turns=turns,forced_stop=forced,override=override,
                           path_length=path_length,elapsed=time.monotonic()-start_time)
                assert len(history)<=400 and (stopped or len(history)==400)
                assert bool(row["success"])==(stopped and row["distance_to_goal"]<3)
                assert bool(row["oracle_success"])==(first_entry is not None)
                tmp=record.with_suffix('.partial')
                tmp.write_text(json.dumps(dict(**row, distances=distances, trace=trace),allow_nan=False))
                tmp.replace(record)
                guard.close()
                print('EPISODE',json.dumps(row),flush=True)
                stream.write((json.dumps(dict(finish=True,environment=args.shard))+'\n').encode())
                stream.flush()
            stream.write(b'{"close":true}\n')
            stream.flush()

    env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','episodes','scenes','panel','socket','out'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument("--run-id",required=True)
    run(p.parse_args())
