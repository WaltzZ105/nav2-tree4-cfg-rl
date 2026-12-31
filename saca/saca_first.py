"""Reuse only verified on-policy first-round samples. Never modify archived F03 data."""
from pathlib import Path
import common as c
from saca_data import compare_archive,load_group
from saca_rules import require,WS

def verify(source):
    source=source.resolve(strict=True)
    require(c.rd==1 and source==c.out.parent/'formal03/round1' and source!=c.work,'invalid source')
    meta=c.read(source/'inputs.json')
    receipt=c.read(source/'schedule.sha.json')
    q=c.read(source/'schedule.json')
    require(receipt['sha']==c.digest(source/'schedule.json') and q['groups']==532
            and len(q['rl'])==40960 and q['parent']==meta['parent_sha']==c.initial
            and q['seed']==meta['seed']==c.seed and meta['round']==1,'not same initial policy')
    require(all(meta['config'][k]==c.config[k] for k in
            ('round1','weights','temperature','seed','stalled','exclude','source_sha')),
            'sampler mismatch')
    require(meta['root_model']==c.read(c.work/'base.json')[0] and
            q['episode_hash']==meta['routes']==c.digest(source/'episodes.json')==c.digest(c.work/'episodes.json')
            and q['slots']==c.digest(source/'slots.json'),'episode order, model or slots changed')
    manifest=c.read(source.parent/'collector.json')
    for file,sha in {'collect.py':'8868ca2138679688b9f06f29d746d43bced61cc837e55e8ea2018f5ce5868c54',
                     'simulator.py':'02d967c4427aab651123126a180dd57880b5be7713e00fea5b6546b02fe075da',
                     'model.py':'ecc7f254ea2f746887ced3d82a0c74b0943d36eb56058c9f2868b4d2feb3d252',
                     'routing.py':c.digest(c.code/'routing.py')}.items():
        require(manifest[file]==sha==c.digest(source.parent/'collector'/file),'collector changed: '+file)
    return dict(source=str(source),inputs=c.digest(source/'inputs.json'),schedule=receipt['sha'],
                count=q['groups'],slots=q['slots'],policy=c.initial,seed=c.seed,
                routes=q['episode_hash'],rollouts=q['groups']*len(WS))

def prepare(source):
    from flow import fixed
    p=verify(source)
    pool=c.read(c.work/'episodes.json')
    source=Path(p['source'])
    slots=c.read(source/'slots.json')
    require(len(slots['order'])==p['count']==len(set(slots['order'])),'invalid route slots')
    fixed(c.work/'slots.json',slots)
    require(c.digest(c.work/'slots.json')==p['slots'],'slot checksum')
    for i,slot in enumerate(slots['order']):
        original=source/'groups'/('%03d'%i)
        target=c.work/'groups'/original.name
        require(not target.is_symlink(),'no shared output directories')
        ep,traces,proof=load_group(original)
        require(ep==pool[slot], 'route assignment mismatch')
        files=['episode.json']
        for w,tr in zip(WS,traces):
            branch='w%.1f'%w
            expect=int(c.sha((ep['id']+str(c.seed)+str(w)).encode())[:15],16)
            require(all(d['seed']==expect for d in tr['decisions']),'wrong sampling seed')
            require({('%03d.pt'%d['tick']) for d in tr['decisions']}<=
                    {f.name for f in (original/branch/'cache').iterdir()},'missing first-round feature')
            files.append(branch+'/trace.json')
        # Copy compact traces locally to this run. Only train.py reads the archived features,
        # checking their original digest for every sample before torch.load.
        fixed(target/'reused.json',dict(source=str(original),trace=proof))
        for file in files+['COMPLETE.json']:
            if not (target/file).exists():c.save(target/file,(original/file).read_bytes())
            require(c.digest(target/file)==c.digest(original/file),'metadata copy failed')
        if i%50==0:print('verified first-round group',i,flush=True)
    fixed(c.work/'matched-source.json',p)
    c.event('reuse_ready',**p)

def compare():
    from flow import fixed
    p=c.read(c.work/'matched-source.json')
    src=Path(p['source'])
    require(verify(src)==p,'stale archive')
    report=compare_archive(src,c.work/'saca',c.config['saca'])
    require(report['counts']['matched']==40960,'incomplete audit')
    fixed(c.out/'matched-audit.json',report)
    c.event('matched_audit',**report['counts'])
