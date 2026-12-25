"""Collect runs/*/metrics.json into one table: mean ± std per model over folds and seeds.
Deep ensembles (runs/deep_ensemble_f*.json) use all their seeds at once, so there is one
per fold and their std is over folds only.

    python summarise.py --runs runs --out results.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd

COLUMNS = ["auroc", "balanced_acc", "macro_f1", "sensitivity", "specificity",
           "ece", "brier", "nll", "aurc", "error_auroc"]


def main(args):
    rows = []
    for path in sorted(Path(args.runs).glob("*/metrics.json")):
        model_name = path.parent.name.split("_f")[0]       # "uncertainty_f0_s1" -> "uncertainty"
        rows.append({"model": model_name, **json.loads(path.read_text())})
    for path in sorted(Path(args.runs).glob("deep_ensemble_f*.json")):  # written by evaluate.py
        rows.append({"model": "deep_ensemble", **json.loads(path.read_text())})
    if not rows:
        raise SystemExit(f"No metrics.json files under {args.runs}")

    df = pd.DataFrame(rows)
    grouped = df.groupby("model")[COLUMNS]
    table = grouped.mean().round(4).astype(str) + " ± " + grouped.std().fillna(0).round(4).astype(str)
    table.insert(0, "runs", grouped.size())
    print(table.to_string())
    if args.out:
        table.to_csv(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="results.csv")
    main(parser.parse_args())
