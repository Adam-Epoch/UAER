# UAER on TN5000

Uncertainty-aware expert routing (after UAE-ViN) compared with static routing,
for benign/malignant thyroid nodule classification on TN5000.

## Files

| File | What it does |
|
| *`config.py`   - Every setting in one dataclass; every field is also a CLI flag |
| `data.py`     - Reads VOC annotations (or `labels.csv`), crops around the nodule, makes stratified folds |
| `model.py`    - `UAERNet`: ConvNeXt → M×M windows → E experts → router → fused prediction |
| `losses.py`   - Cross-entropy, plus a bootstrapped per-expert term that keeps the experts different |
| `metrics.py`  - AUROC, sens/spec, ECE, Brier, NLL, risk–coverage / AURC, error-detection AUROC, bootstrap CIs |
| *`train.py`    - Trains one model on one fold, picks the threshold on validation, tests on the held-out fold |
| `evaluate.py` - Re-tests a checkpoint, a deep ensemble of checkpoints, or an external dataset (TN3K) |
| `visualise.py` - Routing figures like the paper's Fig. 2 |
| `summarise.py` - Mean ± std table across folds and seeds |
| **`run_experiments.py`  - The full comparison |
| `tests/smoke_test.py` - Runs everything on a fake dataset in about 20 s on CPU |

## Setup

conda activate my_env
conda env create -f requirements.yml


Put TN5000 at `data/TN5000/` with `Annotations/*.xml` and `JPEGImages/` (or change root in config).
For an external set, add a `labels.csv` (`path,label,xmin,ymin,xmax,ymax`) to its folder.

## Models compared

All rows share the backbone and number of heads, so differences come from routing alone (aside from deep ensemble which uses 5 x ConvNext and uniform avg).

| Model | Flags |
|---|---|
| Static routing (uniform average of experts) | `--routing static` |
| Learned gate, no uncertainty (λ = 0 ablation) | `--routing learned` |
| **Uncertainty-aware routing | `--routing uncertainty --lam 1.0` |
| Plain ConvNeXt-T (one window, one head) | `--num-experts 1 --grid 1 --routing static --aux-weight 0` |
| Deep ensemble | several plain ConvNeXt-T seeds → `evaluate.py --checkpoints ...` |

Useful ablations: `--lam {0.5,1,2}`, `--num-experts {2,4,6}`, `--grid {1,2,3}`,
`--uncertainty {mutual_info,prob_var,logit_var}`, `--window-agg confidence`, `--crop-margin`.

## !!!

`train.py` prints the mean expert *disagreement* every epoch. If it falls to ~0
the experts have converged to the same function, and uncertainty-aware routing then
behaves exactly like learned routing. Raise `--aux-weight` or lower `--bootstrap-p`.
