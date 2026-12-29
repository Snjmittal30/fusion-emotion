"""File-name parsing, speaker-disjoint splits and speaker-group domains."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

EMOTIONS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
# RAVDESS emotion code -> index in EMOTIONS (calm=02 and surprised=08 are dropped)
RAVDESS_CODES = {"05": 0, "07": 1, "06": 2, "03": 3, "01": 4, "04": 5}


def parse_crema(stem):
    """1001_DFA_ANG_XX -> (speaker, label)."""
    actor, _, emotion, _ = stem.split("_")
    return int(actor), EMOTIONS.index(emotion)


def parse_ravdess(stem):
    """03-01-05-01-02-01-12 -> (speaker, label), or None for unused emotions."""
    parts = stem.split("-")
    if parts[2] not in RAVDESS_CODES:
        return None
    return int(parts[6]), RAVDESS_CODES[parts[2]]


def speaker_folds(speakers, n_folds=5, seed=0):
    """Yield (train, val, test) index arrays with no speaker shared between them.

    Fold k is the test set, fold k+1 validates, the rest train.
    """
    actors = np.random.default_rng(seed).permutation(np.unique(speakers))
    folds = np.array_split(actors, n_folds)
    for k in range(n_folds):
        test = np.isin(speakers, folds[k])
        val = np.isin(speakers, folds[(k + 1) % n_folds])
        yield np.where(~(test | val))[0], np.where(val)[0], np.where(test)[0]


def random_folds(labels, n_folds=5, seed=0):
    """Clip-level stratified folds (speakers leak). Used only to measure the gap."""
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    folds = [test for _, test in skf.split(labels, labels)]
    for k in range(n_folds):
        test, val = folds[k], folds[(k + 1) % n_folds]
        train = np.setdiff1d(np.arange(len(labels)), np.concatenate([test, val]))
        yield train, val, test


def demographic_domains(speakers, csv_path):
    """Four domains: sex x age (at or above the median actor age)."""
    table = pd.read_csv(csv_path).set_index("ActorID")
    cut = table["Age"].median()
    group = {a: 2 * int(r["Sex"] == "Female") + int(r["Age"] >= cut)
             for a, r in table.iterrows()}
    return np.array([group[s] for s in speakers])


def random_domains(speakers, n_groups=4, seed=0):
    """Control condition: speakers assigned to groups at random."""
    actors = np.random.default_rng(seed).permutation(np.unique(speakers))
    group = {a: i % n_groups for i, a in enumerate(actors)}
    return np.array([group[s] for s in speakers])


def load_features(path):
    z = np.load(Path(path), allow_pickle=False)
    return {k: z[k] for k in z.files}
