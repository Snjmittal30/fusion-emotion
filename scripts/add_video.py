"""Add video descriptors to an audio-only .npz. Resumable: saves every 100 clips."""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from femo import features  # noqa: E402

encoder = None


def init():
    global encoder
    import torch
    torch.set_num_threads(1)
    encoder = features.VideoEncoder()


def one(job):
    stem, path = job
    try:
        v, found = encoder(path)
        return stem, v, found
    except Exception as exc:
        print(f"{stem}: {exc}", flush=True)
        return stem, None, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="output of extract_features --audio-only")
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    a = dict(np.load(args.audio))
    parts = args.out.with_suffix("")
    parts.mkdir(parents=True, exist_ok=True)
    ids = [str(i) for i in a["ids"]]
    with Pool(args.workers, initializer=init) as pool:
        for start in range(0, len(ids), 100):
            part = parts / f"{start:06d}.npz"
            if part.exists():
                continue
            jobs = [(i, args.videos / f"{i}.flv") for i in ids[start:start + 100]]
            done = [r for r in pool.map(one, jobs) if r[1] is not None]
            np.savez(part, ids=np.array([r[0] for r in done]),
                     video=np.stack([r[1] for r in done]),
                     face=np.array([r[2] for r in done]))
            print(f"{start + len(jobs)} / {len(ids)}", flush=True)

    loaded = [np.load(p) for p in sorted(parts.glob("*.npz"))]
    video = {str(i): v for z in loaded for i, v in zip(z["ids"], z["video"])}
    keep = np.array([i in video for i in ids])
    out = {k: v[keep] for k, v in a.items()}
    out["video"] = np.stack([video[i] for i in ids if i in video])
    np.savez_compressed(args.out, **out)
    faces = sum(int(z["face"].sum()) for z in loaded)
    print(f"done: {int(keep.sum())} clips, face found in {faces}")


if __name__ == "__main__":
    main()
