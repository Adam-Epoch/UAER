"""Evaluate saved checkpoints.

One checkpoint  -> that model on its own test fold.
Several         -> a deep ensemble: probabilities averaged, uncertainty = mutual
                   information between the members.
--data-root     -> an external dataset (e.g. TN3K); every image in it is used.

    python evaluate.py --checkpoints runs/uncertainty_f0_s0/best.pt
    python evaluate.py --checkpoints runs/single_f0_s*/best.pt --out runs/deep_ensemble_f0.json
    python evaluate.py --checkpoints runs/uncertainty_f0_s0/best.pt --data-root data/TN3K
"""

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from data import ThyroidDataset, load_records, split_records
from metrics import bootstrap_ci, evaluate_predictions
from model import load_checkpoint
from train import get_device, predict


def binary_entropy(p):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def test_records(cfg, data_root=None):
    if data_root:
        return load_records(data_root)
    return split_records(load_records(cfg.data_root), cfg.n_folds, cfg.fold, cfg.val_fraction)[2]


def main(args):
    device = get_device()
    member_probs, thresholds = [], []
    for path in args.checkpoints:
        model, cfg, threshold = load_checkpoint(path, device)
        dataset = ThyroidDataset(test_records(cfg, args.data_root), cfg.img_size, cfg.crop_margin)
        preds = predict(model, DataLoader(dataset, batch_size=args.batch_size), device)
        member_probs.append(preds["prob"])
        thresholds.append(threshold)
    labels = preds["label"]

    if len(member_probs) == 1:
        prob, uncertainty = preds["prob"], preds["uncertainty"]
    else:
        probs = np.stack(member_probs)                    # (members, images)
        prob = probs.mean(0)
        mutual_info = binary_entropy(prob) - binary_entropy(probs).mean(0)
        uncertainty = mutual_info / np.log(2)

    metrics = evaluate_predictions(prob, labels, uncertainty, threshold=float(np.mean(thresholds)))
    metrics = {k: float(v) for k, v in metrics.items()}
    metrics["auroc_95ci"] = [float(v) for v in bootstrap_ci(roc_auc_score, labels, prob)]
    metrics["checkpoints"] = args.checkpoints

    print(json.dumps(metrics, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data-root", default=None, help="external dataset; overrides the training fold split")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", default=None)
    main(parser.parse_args())
