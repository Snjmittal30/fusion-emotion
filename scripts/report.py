"""Table of results, with each method's paired difference from ERM."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from femo.metrics import paired_bootstrap  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    print("| Fusion | Method | Macro-F1 | UAR | Macro-F1 minus ERM, 95% CI |")
    print("| --- | --- | --- | --- | --- |")
    for path in sorted(args.dir.glob("*.json")):
        r = json.loads(path.read_text())
        delta = "-"
        base = args.dir / f"{r['fusion']}_erm.npz"
        if r["method"] != "erm" and base.exists():
            a, b = np.load(path.with_suffix(".npz")), np.load(base)
            d, lo, hi = paired_bootstrap(a["y"], a["pred"], b["pred"],
                                         a["speaker"], n=args.boot)
            delta = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        print(f"| {r['fusion']} | {r['method']} | {r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f} "
              f"| {r['uar_mean']:.3f} ± {r['uar_std']:.3f} | {delta} |")


if __name__ == "__main__":
    main()
