"""Fetch CREMA-D audio, video and actor table. See the dataset licence (ODbL)."""
import argparse
import csv
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "CheyneyComputerScience/CREMA-D/master"
RAW = f"https://raw.githubusercontent.com/{REPO}"
LFS = f"https://media.githubusercontent.com/media/{REPO}"


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def save(job):
    url, path = job
    if path.exists() and path.stat().st_size:
        return None
    try:
        blob = get(url)
        if blob.startswith(b"version https://git-lfs"):
            raise ValueError("LFS pointer, not the file")
        path.write_bytes(blob)
    except Exception as exc:  # report at the end; one bad clip must not stop the run
        return f"{url}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/crema", type=Path)
    out = ap.parse_args().out
    for sub in ("AudioWAV", "VideoFlash"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "VideoDemographics.csv").write_bytes(get(f"{RAW}/VideoDemographics.csv"))
    listing = get(f"{RAW}/SentenceFilenames.csv").decode()
    names = [r["Filename"] for r in csv.DictReader(io.StringIO(listing))]
    jobs = [(f"{LFS}/{sub}/{n}.{ext}", out / sub / f"{n}.{ext}")
            for n in names
            for sub, ext in (("AudioWAV", "wav"), ("VideoFlash", "flv"))]
    with ThreadPoolExecutor(8) as pool:
        errors = [e for e in pool.map(save, jobs) if e]
    print(f"{len(jobs) - len(errors)} of {len(jobs)} files present")
    print("\n".join(errors[:20]))


if __name__ == "__main__":
    main()
