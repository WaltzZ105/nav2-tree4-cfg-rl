"""Validate the pinned input files with Python's standard library. No GPUs or models needed."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "grpo"))
from clean import select

MANIFEST = "0c783890c22461951eb8ed3acb3e745285cf33f3918162bce1fc7d88dd55e55e"
INIT = "af9036ca6c35e70ccd88b03b7065253de17d3e6a76b5238c230b596fa49b5ec2"


def check_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as records:
        return [json.loads(row) for row in records]


def verify(root):
    sums = root / "SHA256SUMS"
    check_file(sums, MANIFEST)
    for line in sums.read_text().splitlines():
        expected, name = line.split("  ", 1)
        check_file(root / name, expected)
    conf = json.loads((REPO / "grpo/config.json").read_text())
    check_file(REPO / "expert/query_ids_512.npy",
               hashlib.sha256((root / "grid/query_ids_512.npy").read_bytes()).hexdigest())
    assert json.loads((REPO / "grpo/exclude.json").read_text()) == json.loads((root / "exclude.json").read_text())
    order = random.Random(conf["seed"] + 71).sample(range(2892312), 30720)
    tasks, scenes, routes = set(), set(), set()
    for i in range(1, 4):
        pool = root / f"pools/round{i}.json.gz"
        check_file(pool, conf[f"round{i}"])
        with gzip.open(pool, "rt") as stream:
            raw = json.load(stream)
        eligible = read_rows(root / f"eligible/round{i}.jsonl.gz")
        assert len(raw) == 2004 and eligible == select(i, raw)
        assert all(e["id"].startswith(("R2R", "RxR")[j % 2] + "/train/") for j, e in enumerate(eligible))
        scenes.update(e["sc"] for e in eligible)
        routes.update(e["id"] for e in eligible)
        replay = read_rows(root / f"replay/round{i}.jsonl.gz")
        dropped = random.Random(conf["seed"] + i * 1000 + 71).sample(range(10240), 1024)
        assert [row["idx"] for row in replay] == order[(i-1)*10240:i*10240]
        assert [j for j, row in enumerate(replay) if row["drop"]] == sorted(dropped)
        tasks.update(row["task"] for row in replay)
        print(f"Round {i}: {len(eligible)} eligible instructions, {len(replay)} replay rows, {len(dropped)} null prompts")
    assert (len(routes), len(scenes), len(tasks)) == (5820, 61, 18556)
    assert routes.isdisjoint(conf["exclude"])
    print("OK: 5,820 route instructions, 61 scenes, 30,720 replay rows from 18,556 instructions")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O or PYTHONOPTIMIZE")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Extracted rl-inputs.zip directory")
    parser.add_argument("--checkpoint", type=Path, help="Optional cfg7200.pt to hash, never deserialized")
    args = parser.parse_args()
    verify(args.inputs)
    if args.checkpoint:
        check_file(args.checkpoint, INIT)
        print("OK: CFG7200")
