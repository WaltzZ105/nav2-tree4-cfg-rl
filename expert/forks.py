"""Original Tree4 fork algorithm, running on HM3D navigation meshes, renderer disabled."""
import ctypes, math, time, json, itertools, os
from pathlib import Path
from functools import lru_cache
from collections import Counter
ctypes.CDLL(None).prctl(15,b'robotwin',0,0,0)
import numpy as np
import habitat_sim as hs
clock=time.perf_counter
TRIES=8
NAMES={'F':'move_forward','L':'turn_left','R':'turn_right'}
AX = {i: 0.25 * complex(math.sin(i * math.pi / 12), math.cos(i * math.pi / 12)) for i in range(-30, 31)}

def endpoint(code):
    xy = 0j
    q = 0
    for a in code:
        if a == 'F':
            xy += AX[q]
        else:
            q += 1 if a == 'R' else -1
    return (xy, q)

def cell(z):
    return (round(abs(z) / 0.05), round((math.degrees(math.atan2(z.real, z.imag)) + 90) / 5))

def options(n):
    return [''.join(x) for x in itertools.product('FLR', repeat=n)]
CODES = [x for x in options(4) if 'F' in x]
XY = {x: endpoint(x)[0] for x in CODES}
CELLS = {x: cell(z) for (x, z) in XY.items()}

def indices():
    """Precompute local endpoints for each prefix and return of up to 8 moves."""
    tails = [w for n in range(9) for w in options(n) if 'LR' not in w and 'RL' not in w]
    ends = [endpoint(w) for w in tails]
    lookup = {}
    for code in CODES:
        (pos, ang) = endpoint(code)
        rot = complex(math.cos(math.radians(ang * 15)), -math.sin(math.radians(ang * 15)))
        grouped = {}
        for (w, (p, q)) in zip(tails, ends):
            if w and code[-1] + w[0] in ('LR', 'RL'):
                continue
            grouped.setdefault((ang + q) % 24, []).append((pos + p * rot, w))
        for (q, entries) in grouped.items():
            lookup.setdefault(q, []).append((code, np.array([x for (x, _) in entries]), tuple((w for (_, w) in entries))))
    return lookup
RETURNS = indices()

@lru_cache(maxsize=16384)
def joins(window):
    """Propose deterministic rejoins in agent space, pending real simulator checks."""
    (z, h) = endpoint(window)
    candidates = {}
    for (code, ends, suffixes) in RETURNS.get(h % 24, ()):
        if 'LR' in code or 'RL' in code:
            continue
        if code == window[:4] or CELLS[code] == cell(endpoint(window[:4])[0]):
            continue
        errors = abs(ends - z)
        ix = np.flatnonzero(errors <= 0.25001)
        if not len(ix):
            continue
        best = sorted(ix, key=lambda j: (len(suffixes[j]), round(float(errors[j]), 6), suffixes[j]))
        candidates[code] = tuple((suffixes[j] for j in best))
    return candidates

def setup():
    global sim, ag, nav, scene
    cf = hs.SimulatorConfiguration()
    cf.scene_id = 'NONE'
    cf.create_renderer = False
    cf.enable_physics = False
    ac = hs.agent.AgentConfiguration()
    ac.sensor_specifications = []
    for (a, name) in NAMES.items():
        ac.action_space[name].actuation.amount = 0.25 if a == 'F' else 15.0
    sim = hs.Simulator(hs.Configuration(cf, [ac]))
    ag = sim.get_agent(0)
    ag.controls.move_filter_fn = sim.step_filter
    nav = sim.pathfinder
    scene = None

def dist(p, q):
    sp = hs.ShortestPath()
    sp.requested_start = p
    sp.requested_end = q
    return float(sp.geodesic_distance) if nav.find_path(sp) else float('inf')

def state(d):
    s = hs.AgentState()
    s.position = np.asarray(d['p'], dtype='f')
    s.rotation = hs.utils.common.quat_from_coeffs(d['q'])
    return s

def go(s, code):
    ag.set_state(s, reset_sensors=False)
    seq = [s]
    for a in code:
        if ag.act(NAMES[a]):
            return None
        q = ag.get_state()
        if a == 'F' and math.dist(q.position, seq[-1].position) < 0.01:
            return None
        seq.append(q)
    return seq

def xz_distance(p, q):
    return math.hypot(p[0] - q[0], p[2] - q[2])

def move(a, b):
    return hs.utils.common.quat_rotate_vector(a.rotation.inverse(), b.position - a.position)

def check(base, t, prefix, tail, goal, c):
    """Run from the true fork pose and replay the parent suffix from the new pose."""
    c['replay_attempts'] += 1
    (seq, poses) = base
    h = prefix + tail
    if t and seq[t - 1] + h[0] in ('LR', 'RL') or (len(seq) > t + 8 and h[-1] + seq[t + 8] in ('LR', 'RL')):
        c['seam_inverse'] += 1
        return
    path = go(poses[t], h)
    if path is None:
        c['collision'] += 1
        return
    anchor = poses[t + 8]
    if math.dist(path[-1].position, anchor.position) > 0.2501 or dist(path[-1].position, anchor.position) > 0.2501:
        c['miss_join'] += 1
        return
    if abs((path[-1].rotation.inverse() * anchor.rotation).real) < 0.999999:
        c['heading'] += 1
        return
    remain = seq[t + 8:]
    rest = go(path[-1], remain)
    if rest is None:
        c['tail_collision'] += 1
        return
    if dist(rest[-1].position, goal) >= 3:
        c['miss_goal'] += 1
        return
    if any((math.dist(x.position, y.position) > 0.2502 for (x, y) in zip(rest, poses[t + 8:]))):
        c['tail_drift'] += 1
        return
    z = move(path[0], path[4])
    if abs(complex(float(z[0]), -float(z[2])) - XY[prefix]) > 0.01:
        c['grid_change'] += 1
        return
    return (seq[:t] + h + remain, poses[:t] + path + rest[1:])

def branch(base, t, limit, goal, c):
    """Keep the anchor, then diversify initial action and spatial endpoint."""
    (seq, poses) = base
    window = seq[t:t + 8]
    key = window[:4]
    if len(window) < 8:
        return []
    c['expanded'] += 1
    choices = joins(window)
    c['prefixes'] += len(choices)
    picked = [key]
    used = {cell(endpoint(key)[0])}
    new = []
    available = set(choices)
    start = clock()
    for _ in range(limit):
        ps = [endpoint(a)[0] for a in picked]
        kinds = {a[0] for a in picked}
        rank = lambda a: (int(a[0] in kinds), -round(min((abs(XY[a] - z) for z in ps)), 5), len(choices[a][0]), a)
        ok = False
        for a in sorted(available, key=rank):
            available.remove(a)
            if CELLS[a] in used:
                continue
            for tail in choices[a][:TRIES]:
                result = check(base, t, a, tail, goal, c)
                if result is None:
                    continue
                sep = min((abs(XY[a] - p) for p in ps))
                new.append((sep, result))
                picked.append(a)
                used.add(CELLS[a])
                ok = True
                break
            if ok:
                break
        if not ok:
            break
    c['validate_s'] += clock() - start
    return new

def targets(occ):
    """Max of unit-peak kernels with sparse per-action responsibilities."""
    rr = np.arange(31)[:, None] * 0.05
    aa = np.arange(37)[None, :] * 5.0 - 90
    kernels = []
    for (code, (radius, deg)) in occ.items():
        if radius > 1.50001 or abs(deg) > 90.0001:
            return None
        logw = -0.5 * (((rr - radius) / 0.1) ** 2 + ((aa - deg) / 5) ** 2)
        kernels.append(np.exp(logw - logw.max()))
    ker = np.stack(kernels)
    heat = ker.max(0)
    keep = heat > 0.3
    local = ker[:, keep]
    local[local < 0.95 * heat[keep]] = 0
    mass = local / local.sum(axis=0)
    assert np.isfinite(mass).all() and np.allclose(mass.sum(0), 1)
    return (heat.astype('f'), np.flatnonzero(keep), mass.astype('f'))

def rows(paths):
    """Keep three complete paths plus two correction and two terminal windows on the others."""
    by = {}
    for a in paths:
        for t in range(0, len(a) + 1, 4):
            by.setdefault(a[:t], set()).add(a[t:t + 4].ljust(4, 'S'))
    seq = paths[0]
    full = {seq}
    while len(full) < min(3, len(paths)):
        full.add(min((a for a in paths if a not in full), key=lambda s: (sum((s[:4] == u[:4] for u in full)), len(s), s)))
    keep = set()
    for a in paths:
        hs0 = [a[:j] for j in range(0, len(a) + 1, 4)]
        if a in full:
            keep.update(hs0)
            continue
        split = max((j for (j, h) in enumerate(hs0) if len(by[h]) > 1))
        keep.update(hs0[:split + 3])
        keep.update(hs0[-2:])
    return (by, keep)

SOURCE_SHA="58bb3a8037b20382a64e88c6cd4025fe8c5413b39ea04c71b05e5c3064e2c6e1"
