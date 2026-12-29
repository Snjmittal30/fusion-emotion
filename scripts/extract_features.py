"""Write one .npz of clip descriptors for a corpus."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from femo import data, features  # noqa: E402


def pairs(root, corpus):
    """Yield (audio_path, video_path, speaker, label)."""
    if corpus == "crema":
        for wav in sorted((root / "AudioWAV").glob("*.wav")):
            vid = root / "VideoFlash" / f"{wav.stem}.flv"
            if vid.exists():
                yield (wav, vid, *data.parse_crema(wav.stem))
    else:  # RAVDESS speech: audio 03-..wav, full-AV video 01-..mp4
        videos = {p.stem[3:]: p for p in root.rglob("01-*.mp4")}
        for wav in sorted(root.rglob("03-01-*.wav")):
            parsed = data.parse_ravdess(wav.stem)
            if parsed and wav.stem[3:] in videos:
                yield (wav, videos[wav.stem[3:]], *parsed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--corpus", choices=["crema", "ravdess"], required=True)
    ap.add_argument("--audio", choices=["stats", "wav2vec"], default="stats")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    video = features.VideoEncoder()
    audio = features.Wav2Vec() if args.audio == "wav2vec" else features.audio_stats
    rows, skipped, faces = [], [], 0
    for wav, vid, speaker, label in pairs(args.root, args.corpus):
        try:
            a = audio(features.load_audio(wav))
            v, found = video(vid)
        except Exception as exc:
            skipped.append(f"{wav.name}: {exc}")
            continue
        faces += found
        rows.append((wav.stem, a, v, label, speaker))
    if not rows:
        sys.exit(f"no usable clips under {args.root}")
    ids, a, v, y, s = zip(*rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, ids=np.array(ids), audio=np.stack(a),
                        video=np.stack(v), y=np.array(y), speaker=np.array(s))
    print(f"{len(rows)} clips, face found in {faces}, skipped {len(skipped)}")
    print("\n".join(skipped))


if __name__ == "__main__":
    main()
