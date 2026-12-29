"""Every fusion x method on 5 folds, with the same tuning budget for each."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from femo import data  # noqa: E402
from femo.metrics import macro_f1, uar  # noqa: E402
from femo.train import METHODS, fit, predict, standardise  # noqa: E402

LRS = [1e-3, 3e-4]


def grid(method):
    """Six settings per method: 2 learning rates x 3 values of one knob."""
    if method in ("erm", "wa"):
        return [{"lr": lr, "p": p} for lr, p in itertools.product(LRS, [0.2, 0.3, 0.5])]
    return [{"lr": lr, "strength": s} for lr, s in itertools.product(LRS, [0.1, 1.0, 10.0])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--demographics", help="VideoDemographics.csv (else random groups)")
    ap.add_argument("--protocol", choices=["speaker", "random", "cross"], default="speaker")
    ap.add_argument("--target", help="features of the unseen corpus (protocol=cross)")
    ap.add_argument("--fusions", nargs="+", default=["early", "late", "gated"])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--modality-dropout", type=float, default=0.0)
    ap.add_argument("--out", default="results/speaker", type=Path)
    args = ap.parse_args()

    src = data.load_features(args.features)
    domains = (data.demographic_domains(src["speaker"], args.demographics)
               if args.demographics else data.random_domains(src["speaker"]))
    if args.protocol == "random":
        splits = list(data.random_folds(src["y"]))
    else:
        splits = list(data.speaker_folds(src["speaker"]))
    if args.protocol == "cross":
        tgt = data.load_features(args.target)
        n = len(src["y"])
        train, val, test = splits[0]
        splits = [(np.concatenate([train, test]), val, np.arange(n, n + len(tgt["y"])))]
        src = {k: np.concatenate([src[k], tgt[k]]) for k in ("audio", "video", "y", "speaker")}
        domains = np.concatenate([domains, np.zeros(len(tgt["y"]), int)])

    args.out.mkdir(parents=True, exist_ok=True)
    test_idx = np.concatenate([s[2] for s in splits])
    y, speakers = src["y"][test_idx], src["speaker"][test_idx]
    for fusion, method in itertools.product(args.fusions, args.methods):
        preds, chosen = [[] for _ in range(args.seeds)], []
        for split in splits:
            trials = []
            for cfg in grid(method):  # selection uses validation speakers only
                score, pred, _ = fit(src, domains, split, fusion, method,
                                     seed=0, epochs=args.epochs,
                                     modality_dropout=args.modality_dropout, **cfg)
                trials.append((score, cfg, pred))
            _, cfg, first = max(trials, key=lambda t: t[0])
            chosen.append(cfg)
            preds[0].append(first)
            for seed in range(1, args.seeds):
                preds[seed].append(fit(src, domains, split, fusion, method, seed=seed,
                                       epochs=args.epochs,
                                       modality_dropout=args.modality_dropout, **cfg)[1])
        preds = np.array([np.concatenate(p) for p in preds])
        f1 = [macro_f1(y, p) for p in preds]
        rec = [uar(y, p) for p in preds]
        name = f"{fusion}_{method}"
        np.savez_compressed(args.out / f"{name}.npz", pred=preds, y=y, speaker=speakers)
        (args.out / f"{name}.json").write_text(json.dumps({
            "fusion": fusion, "method": method, "protocol": args.protocol,
            "macro_f1_mean": float(np.mean(f1)), "macro_f1_std": float(np.std(f1)),
            "uar_mean": float(np.mean(rec)), "uar_std": float(np.std(rec)),
            "modality_dropout": args.modality_dropout, "n_test": int(len(y)), "seeds": args.seeds, "chosen": chosen}, indent=2))
        print(f"{name}: macro-F1 {np.mean(f1):.4f} +/- {np.std(f1):.4f}", flush=True)


if __name__ == "__main__":
    main()
