# fusion-emotion

Does audio-visual emotion recognition still work on speakers the model has never
heard or seen, and at which fusion level does it degrade least?

**Status:** audio-only baseline run on all 7,442 CREMA-D clips. Video, fusion,
wav2vec and RAVDESS experiments have not been run.

## Audio-only results

276-d statistics, speaker-disjoint 5-fold, sex x age domains, 5 seeds. `±` is the
spread over seeds; the interval is a paired bootstrap over speakers.

| Fusion | Method | Macro-F1 | UAR | Macro-F1 minus ERM, 95% CI |
| --- | --- | --- | --- | --- |
| audio | coral | 0.441 ± 0.002 | 0.447 ± 0.002 | -0.000 [-0.004, +0.004] |
| audio | dann | 0.438 ± 0.004 | 0.445 ± 0.004 | -0.003 [-0.007, +0.001] |
| audio | erm | 0.441 ± 0.002 | 0.447 ± 0.002 | - |
| audio | groupdro | 0.441 ± 0.003 | 0.448 ± 0.002 | +0.000 [-0.004, +0.005] |
| audio | mixup | 0.438 ± 0.003 | 0.445 ± 0.004 | -0.002 [-0.006, +0.002] |
| audio | wa | 0.441 ± 0.003 | 0.450 ± 0.003 | -0.000 [-0.004, +0.004] |

ERM on random clip folds (speakers shared) scores 0.484 macro-F1, against 0.441 on
unseen speakers. No method differs from ERM beyond its interval.
Reproduce with `--audio-only` on extraction and `--fusions audio` on `run.py`.

## Setting

Multi-source domain generalization: no audio, video or labels from test speakers
are used for training, scaling or model selection.

| Part | Choice |
| --- | --- |
| Data | CREMA-D (6 emotions, 91 actors); RAVDESS speech as an unseen corpus |
| Audio | 276-d time-averaged statistics, or wav2vec 2.0 mean and std |
| Video | 16 frames, one face box per clip, ImageNet ResNet-18, mean and std |
| Fusion | early, late, gated |
| Methods | ERM, class-conditional CORAL, DANN, GroupDRO, mixup, weight averaging |
| Domains | sex x age groups of training actors (random groups as a control) |
| Splits | 5 folds with disjoint speakers: 3 train, 1 validate, 1 test |
| Scores | macro-F1 and UAR over 5 seeds; paired bootstrap over speakers |

Each method gets six settings per fold, chosen on validation speakers with one
seed. `wa` averages epoch weights from the sixth epoch on; it is a simpler
relative of SWAD, not SWAD itself.

MixStyle is left out. On mean-and-std pooled frame features, swapping style
statistics amounts to interpolating whole inputs without their labels.

## Run

    pip install -r requirements.txt
    python -m pytest                      # synthetic data only
    python scripts/download_crema.py --out data/crema
    python scripts/extract_features.py --corpus crema --root data/crema --out features/crema.npz
    D=data/crema/VideoDemographics.csv
    python scripts/run.py --features features/crema.npz --demographics $D --out results/speaker
    python scripts/run.py --features features/crema.npz --demographics $D --protocol random --out results/random
    python scripts/report.py results/speaker

Cross-corpus (add `--audio wav2vec` to both extractions to use wav2vec):

    python scripts/extract_features.py --corpus ravdess --root data/ravdess --out features/ravdess.npz
    python scripts/run.py --features features/crema.npz --demographics $D --protocol cross --target features/ravdess.npz --out results/cross

The ResNet-18 weights come from `download.pytorch.org` and wav2vec from
`huggingface.co`. Datasets and features are not committed; follow each
dataset's licence.
