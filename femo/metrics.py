"""Scores and a speaker-level paired bootstrap."""
import numpy as np
from sklearn.metrics import f1_score, recall_score

LABELS = list(range(6))


def macro_f1(y, p):
    return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)


def uar(y, p):
    return recall_score(y, p, labels=LABELS, average="macro", zero_division=0)


def _f1_from_counts(m):
    """Macro-F1 from 6x6 confusion matrices stacked along the first axis."""
    tp = np.diagonal(m, axis1=-2, axis2=-1)
    support = m.sum(-1) + m.sum(-2)
    return (2 * tp / np.maximum(support, 1)).mean(-1)


def paired_bootstrap(y, pred_a, pred_b, speakers, n=2000, seed=0):
    """Macro-F1(a) - macro-F1(b), resampling whole speakers.

    pred_a and pred_b have shape (seeds, clips). Returns (difference, lo, hi).
    """
    rng = np.random.default_rng(seed)
    ids, who = np.unique(speakers, return_inverse=True)

    def counts(pred):  # (speakers, seeds, 6, 6)
        out = np.zeros((len(ids), len(pred), 6, 6))
        for k, p in enumerate(pred):
            np.add.at(out, (who, k, y, p), 1)
        return out

    a, b = counts(pred_a), counts(pred_b)

    def diff(w):
        return float(np.mean(_f1_from_counts(np.tensordot(w, a, 1))
                             - _f1_from_counts(np.tensordot(w, b, 1))))

    boot = [diff(np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids)))
            for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return diff(np.ones(len(ids))), float(lo), float(hi)
