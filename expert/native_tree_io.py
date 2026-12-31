"""NAV2 indexed tar format. Atomic shard completion follows native STOP and payload checks."""
import gzip
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import tarfile
import zipfile
from collections import Counter
from functools import lru_cache
import numpy as np

ROOT = Path(os.environ["TREE4_ROOT"])
ACTIONS = "FLRS"
WORDS = [''.join(w) for w in itertools.product(ACTIONS,repeat=4)
         if all(w[i]=='S' for i in range(1,4) if 'S' in w[:i])]
CLASSES = {w:i for i,w in enumerate(WORDS)}
CODES = np.array([sum(ACTIONS.index(a) << (6-2*k) for k,a in enumerate(w)) for w in WORDS],dtype='<i2')
assert len(WORDS)==121 and WORDS[0]=='FFFF' and WORDS[-1]=='SSSS'
RAD = np.arange(31,dtype='f')*.05
ANG = np.arange(37,dtype='f')*5-90

def dumps(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def atomic(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(dumps(data))
    os.replace(tmp,path)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()

@lru_cache(None)
def header(shape,dtype):
    buf=io.BytesIO()
    np.lib.format.write_array_header_1_0(buf,dict(descr=dtype,fortran_order=False,shape=shape))
    return buf.getvalue()

def encode(out, names):
    hm,idx,weights=out
    assert np.isfinite(hm).all() and hm.max()==1 and hm.min()>=0
    assert np.array_equal(idx,np.flatnonzero(hm>.30))
    ids=np.array([CLASSES[a] for a in names],dtype=np.int16)
    assert np.all(weights.max(axis=1)>0)
    dist=np.zeros((31*37,len(WORDS)),dtype='<f4')
    dist[idx[:,None],ids[None,:]]=weights.T
    hard=np.full(31*37,-1,dtype='<i2')
    hard[idx]=dist[idx].argmax(axis=1)
    hard=hard.reshape(31,37)
    arrays=dict(heatmap_target=hm, action_class_distribution=dist.reshape(31,37,-1),
                action_class_target=hard, action_loss_mask=hard>=0,
                radial_centers_m=RAD,bearing_centers_deg=ANG,valid_base4_codes=CODES)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name,x in arrays.items():
            z.writestr(name+'.npy',header(x.shape,x.dtype.str)+x.tobytes())
    return buf.getvalue()

def member(tar,name,blob):
    entry=tarfile.TarInfo(name)
    entry.size=len(blob)
    tar.addfile(entry,io.BytesIO(blob))
    return dict(member=name,offset=tar.offset-((len(blob)+511)//512)*512,size=len(blob))

def validate_label(data,names):
    with np.load(io.BytesIO(data),allow_pickle=False) as lab:
        assert np.array_equal(lab['valid_base4_codes'],CODES)
        heat=lab['heatmap_target']
        mask=lab['action_loss_mask']
        dist=lab['action_class_distribution']
        hard=lab['action_class_target']
    assert heat.shape==(31,37) and heat.max()==1.0 and np.isfinite(heat).all()
    assert dist.shape==(31,37,121) and np.array_equal(mask,heat>.30)
    assert np.all(hard[~mask]==-1) and np.all(hard[mask]==dist[mask].argmax(1))
    assert np.allclose(dist.sum(2),mask,atol=1e-6) and np.all(dist>=0)
    assert set(np.where(dist[mask]>0)[1].tolist())=={CLASSES[a] for a in names}

class Writer:
    def __init__(self,key,ins):
        self.key=key
        self.ins=ins
        self.stats=Counter()
        self.modes=Counter()
        self.cover=np.zeros((31,37),dtype='<u8')
        self.offsets=[]
        self.traces=[]
        self.tmp=ROOT/'work'/key
        self.tmp.mkdir(exist_ok=True)
        self.tar=tarfile.open(str(self.tmp/'data.tar'),'w')
        self.index=open(self.tmp/'manifest.jsonl','wb',buffering=2**20)
        self.blobs=hashlib.sha256()
        self.issues=[]
    def emit(self,i,j,eps,h,rgb,occ,target):
        name=f'g{i:05d}/n{j:04d}'
        codes=list(occ)
        lab=encode(target,codes)
        if j==0 or j%100==0:
            validate_label(lab,codes)
        self.blobs.update(rgb)
        self.blobs.update(lab)
        rr=member(self.tar,name+'.jpg',rgb)
        lr=member(self.tar,name+'.npz',lab)
        branches=[dict(actions=a,class_id=CLASSES[a],radius=r,bearing=ang)
                  for a,(r,ang) in occ.items()]
        assert len(h)%4==0 and 'S' not in h
        rec=dict(archive=f'shards/{self.key}/data.tar',rgb_ref=rr,labels_ref=lr,
                 node_id=j,geometry_id=i,tick=len(h),history_action_ids=['SFLR'.index(a) for a in h[-16:]],
                 branches=branches)
        for ep in eps:
            x=self.ins[ep]
            assert x['index']==ep and x['shard']==i and x['instruction'].strip()
            task=x['episode']
            self.offsets.append(self.index.tell())
            self.index.write((dumps(dict(rec,instruction=x['instruction'],episode=int(task.split('/')[-1]),
                    alignment_task=task,sample_id=f'{task}/{name}',instruction_index=ep))+'\n').encode())
        self.cover+=np.asarray(target[0]>.30,dtype='<u8')*len(eps)
        self.stats['frames']+=1
        self.stats['rows']+=len(eps)
        self.stats['forks']+=int(len(codes)>1)
        self.stats['multimodal_rows']+=len(eps)*int(len(codes)>1)
        self.stats['stop_frames']+=int(any('S' in a for a in codes))
        self.stats['stop_rows']+=len(eps)*int(any('S' in a for a in codes))
        self.modes['|'.join(codes)]+=len(eps)
    def finish(self):
        self.index.close()
        self.tar.close()
        assert len(self.offsets)==self.stats['rows']
        assert self.stats['stop_frames']==self.stats['retained_paths']
        np.save(self.tmp/'offsets.npy',np.array(self.offsets,dtype='<u8'))
        np.save(self.tmp/'coverage.npy',self.cover)
        atomic(self.tmp/'traces.json',self.traces)
        atomic(self.tmp/'issues.json',self.issues)
        # Every tar member is read from disk and compared against the encoded byte stream.
        h=hashlib.sha256()
        n=0
        with tarfile.open(str(self.tmp/'data.tar'),'r:') as tar:
            for ent in tar:
                raw=tar.extractfile(ent).read()
                assert len(raw)==ent.size and ent.name.endswith('.jpg' if n%2==0 else '.npz')
                h.update(raw)
                n+=1
        assert n==2*self.stats['frames'] and h.digest()==self.blobs.digest()
        checks={f.name:digest(f) for f in self.tmp.iterdir() if f.name in
                ('data.tar','manifest.jsonl','offsets.npy','coverage.npy','traces.json','issues.json')}
        done=dict(key=self.key,stats=self.stats,modes=self.modes,checks=checks)
        atomic(self.tmp/'done.json',done)
        os.rename(self.tmp,ROOT/'shards'/self.key)
        return done
