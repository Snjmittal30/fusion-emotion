"""Checks on synthetic features. These are not experimental results."""
import numpy as np
import pytest

from femo import data
from femo.metrics import macro_f1, paired_bootstrap
from femo.train import METHODS, fit, standardise


def synthetic(n_speakers=20, per_cell=4, seed=0):
    rng = np.random.default_rng(seed)
    speaker = np.repeat(np.arange(n_speakers), 6 * per_cell)
    y = np.tile(np.repeat(np.arange(6), per_cell), n_speakers)
    centre = rng.normal(size=(6, 16))
    offset = rng.normal(size=(n_speakers, 16))
    make = lambda: (centre[y] + 0.5 * offset[speaker]
                    + rng.normal(size=(len(y), 16))).astype(np.float32)
    return {"audio": make(), "video": make(), "y": y, "speaker": speaker}


def test_speaker_folds_are_disjoint_and_cover_all():
    d = synthetic()
    seen = []
    for tr, va, te in data.speaker_folds(d["speaker"]):
        groups = [set(d["speaker"][i]) for i in (tr, va, te)]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        assert len(tr) + len(va) + len(te) == len(d["y"])
        seen += list(te)
    assert sorted(seen) == list(range(len(d["y"])))


def test_scaler_ignores_held_out_rows():
    x = synthetic()["audio"]
    train = np.arange(100)
    changed = x.copy()
    changed[100:] += 1000
    assert np.allclose(standardise(x, train)[train], standardise(changed, train)[train])


def test_file_name_parsing():
    assert data.parse_crema("1001_DFA_ANG_XX") == (1001, 0)
    assert data.parse_ravdess("03-01-05-01-02-01-12") == (12, 0)
    assert data.parse_ravdess("03-01-08-01-02-01-12") is None


@pytest.mark.parametrize("fusion", ["early", "late", "gated", "audio", "video"])
@pytest.mark.parametrize("method", METHODS)
def test_every_combination_learns(fusion, method):
    d = synthetic()
    split = next(data.speaker_folds(d["speaker"]))
    score, pred, _ = fit(d, data.random_domains(d["speaker"]), split, fusion,
                         method, epochs=15, batch=96)
    assert len(pred) == len(split[2])
    assert score > 0.5  # chance is about 0.17


def test_bootstrap_of_identical_predictions_is_zero():
    d = synthetic()
    p = d["y"][None, :]
    assert paired_bootstrap(d["y"], p, p, d["speaker"], n=50) == (0, 0, 0)


def test_bootstrap_point_estimate_matches_sklearn():
    d = synthetic()
    rng = np.random.default_rng(1)
    a, b = rng.integers(6, size=(2, 2, len(d["y"])))
    got = paired_bootstrap(d["y"], a, b, d["speaker"], n=20)[0]
    want = np.mean([macro_f1(d["y"], i) - macro_f1(d["y"], j) for i, j in zip(a, b)])
    assert got == pytest.approx(want)
