"""Speaker gap per model, and differences between models on unseen speakers."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from femo.metrics import paired_bootstrap  # noqa: E402

root = Path("results")


def score(split, model):
    return json.loads((root / split / f"{model}_erm.json").read_text())["macro_f1_mean"]


print("| Model (ERM) | Shared speakers | Unseen speakers | Gap |\n| --- | --- | --- | --- |")
for m in ["audio", "video", "early", "late", "gated"]:
    r, s = score("random", m), score("speaker", m)
    print(f"| {m} | {r:.3f} | {s:.3f} | {r - s:.3f} |")
print("\n| Unseen speakers, ERM | Macro-F1 difference | 95% CI |\n| --- | --- | --- |")
for a, b in [("early", "late"), ("early", "gated"), ("gated", "late"),
             ("early", "video"), ("video", "audio")]:
    x, z = (np.load(root / "speaker" / f"{m}_erm.npz") for m in (a, b))
    d, lo, hi = paired_bootstrap(x["y"], x["pred"], z["pred"], x["speaker"])
    print(f"| {a} - {b} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
