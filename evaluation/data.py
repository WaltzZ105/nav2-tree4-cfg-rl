"""Offline, verified unpacking. Data are separate from the old 128-route panel."""
import fcntl, gzip, hashlib, json, os, shutil, tarfile, tempfile
from pathlib import Path
from training.tree4_labels import sha
ROOT=Path(__file__).resolve().parent
TAR_SHA="036e7448798c1dfdc79dbd2397e8b8f9de2110d8f8db68c09a33a7e3dd0ce124"
ASSETS=json.loads((ROOT/"assets.json").read_bytes())
def panel(n):
    rows=list(map(tuple,json.loads((ROOT/f"panel{n}.json").read_bytes())))
    if len(rows)!=n or len(set(rows))!=n:raise ValueError(f"Incorrect panel {n}")
    return rows

def check_data(data):
    for name,entry in ASSETS.items():
        f=data/name
        if f.is_symlink() or not f.is_file() or f.stat().st_size!=entry["bytes"] or sha(f)!=entry["sha256"]:
            raise ValueError(f"Missing or mismatched asset {name}")
    with gzip.open(data/"val_unseen.json.gz") as f:eps=json.load(f)["episodes"]
    traj={(Path(x["scene_id"]).parent.name,str(x["episode_id"])):x["trajectory_id"] for x in eps}
    if not (len(eps)==len(traj)==1839 and len(set(traj.values()))==613 and len({s for s,_ in traj})==11
            and set(panel(128))<set(panel(640))<set(panel(1839))==set(traj)):
        raise ValueError("Wrong R2R val_unseen dataset")
    return traj

def prepare(path):
    path=path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent/("."+path.name+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():return check_data(path)
        src=ROOT/"r2r1839.tar"
        if sha(src)!=TAR_SHA:raise ValueError("Incomplete download of r2r1839.tar, check HF access and LFS")
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            dst=Path(tmp)/"r2r"
            with tarfile.open(src,"r:") as tar:
                if sorted(tar.getnames())!=sorted(ASSETS):raise ValueError("Unexpected archive contents")
                for item in tar:
                    f=dst/item.name
                    if not item.isfile() or item.size!=ASSETS[item.name]["bytes"] or ".." in Path(item.name).parts or Path(item.name).is_absolute():
                        raise ValueError(item.name)
                    f.parent.mkdir(parents=True,exist_ok=True)
                    with tar.extractfile(item) as inf, f.open("xb") as out:shutil.copyfileobj(inf,out)
            traj=check_data(dst)
            dst.rename(path)
            return traj
