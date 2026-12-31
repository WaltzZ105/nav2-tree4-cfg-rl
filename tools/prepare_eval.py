"""Extract a verified R2R evaluation split using this repository's pinned reader."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "evaluation"))
import data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Folder containing r2r1839.tar")
    parser.add_argument("destination", type=Path, help="New output folder, or an existing split to verify")
    args = parser.parse_args()
    # The original reader expects the tar and its three panel definitions side by side.
    with TemporaryDirectory() as temp:
        data.ROOT = Path(temp)
        for n in (128, 640, 1839):
            (data.ROOT / f"panel{n}.json").symlink_to(repo / "evaluation" / f"panel{n}.json")
        (data.ROOT / "r2r1839.tar").symlink_to(args.snapshot.resolve() / "r2r1839.tar")
        episodes = data.prepare(args.destination)
    print(f"Verified {len(episodes)} episodes in {args.destination.resolve()}")


if __name__ == "__main__":
    main()
