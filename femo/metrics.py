"""Scores and a speaker-level paired bootstrap."""
import numpy as np
from sklearn.metrics import f1_score, recall_score

LABELS = list(range(6))


def macro_f1(y, p):
    return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)


def uar(y, p):
    return recall_score(y, p, labels=LABELS, average="macro", zero_division=0)


def paired_bootstrap(y, pred_a, pred_b, speakers, n=2000, seed=0):
    """Macro-F1(a) - macro-F1(b), resampling whole speakers.

    pred_a and pred_b have shape (seeds, clips). Returns (difference, lo, hi).
    """
    rng = np.random.default_rng(seed)
    rows = [np.where(speakers == s)[0] for s in np.unique(speakers)]

    def diff(i):
        return np.mean([macro_f1(y[i], a[i]) - macro_f1(y[i], b[i])
                        for a, b in zip(pred_a, pred_b)])

    boot = [diff(np.concatenate([rows[k] for k in
                                 rng.integers(len(rows), size=len(rows))]))
            for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return diff(np.arange(len(y))), lo, hi
