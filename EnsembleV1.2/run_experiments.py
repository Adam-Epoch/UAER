"""Full comparison: 5 folds x 3 seeds for the routing variants, plus a 5-seed deep
ensemble per fold.

    python run_experiments.py              # run everything
    python run_experiments.py --dry-run    # only list what would run

Safe to stop (Ctrl+C) and restart: finished runs with the same config are skipped.
Any other flag is passed on to train.py, e.g. a quick trial of the whole pipeline:

    python run_experiments.py --epochs 1 --out-dir runs_trial
"""

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from config import ROUTINGS, parse_config

HERE = Path(__file__).resolve().parent
FOLDS = range(5)
ROUTING_SEEDS = range(3)
ENSEMBLE_SEEDS = range(5)


def experiments(fold):
    """Yields the train.py flags for every run in one fold."""
    for seed in ROUTING_SEEDS:
        for routing in ROUTINGS:
            yield ["--fold", str(fold), "--seed", str(seed), "--routing", routing]
    # Deep-ensemble members: plain ConvNeXt-T (one window, one head), different seeds.
    for seed in ENSEMBLE_SEEDS:
        yield ["--fold", str(fold), "--seed", str(seed), "--routing", "static", "--num-experts", "1",
               "--grid", "1", "--aux-weight", "0", "--run-name", f"single_f{fold}_s{seed}"]


def is_finished(cfg) -> bool:
    """True if this exact config has already been trained and tested."""
    run_dir = Path(cfg.out_dir) / cfg.name
    config, metrics = run_dir / "config.json", run_dir / "metrics.json"
    if not (config.exists() and metrics.exists() and (run_dir / "best.pt").exists()):
        return False
    # train.py writes config.json first and metrics.json last, so older metrics belong to an earlier run.
    return metrics.stat().st_mtime >= config.stat().st_mtime and json.loads(config.read_text()) == asdict(cfg)


def run(script, *args) -> bool:
    """Runs a script in its own process (which frees all GPU memory afterwards)."""
    return subprocess.run([sys.executable, str(HERE / script), *map(str, args)]).returncode == 0


def main(dry_run, extra):
    runs = [(fold, extra + flags) for fold in FOLDS for flags in experiments(fold)]
    out_dir = Path(parse_config(extra).out_dir)
    print(f"{len(runs)} runs, saved to {out_dir.resolve()}", flush=True)

    failed = []
    for i, (fold, flags) in enumerate(runs, 1):
        cfg = parse_config(flags)
        label = f"[{i}/{len(runs)}] {cfg.name}"
        if is_finished(cfg):
            print(f"{label}: already done, skipping", flush=True)
        elif dry_run:
            print(f"{label}: would run")
        else:
            print(f"\n=== {label} ===", flush=True)
            start = time.time()
            ok = run("train.py", *flags)
            print(f"{label}: {'finished' if ok else 'FAILED'} after {(time.time() - start) / 60:.1f} min", flush=True)
            if not ok:
                failed.append(cfg.name)  # carry on, so one bad run doesn't waste the night

    if dry_run:
        return

    for fold in FOLDS:
        members = [cfg for f, cfg in ((f, parse_config(flags)) for f, flags in runs)
                   if f == fold and cfg.name.startswith("single_")]
        name = f"deep_ensemble_f{fold}"
        print(f"\n=== {name} ===", flush=True)
        if not all(is_finished(cfg) for cfg in members):
            print("Skipped: not every member finished training")
            failed.append(name)
        elif not run("evaluate.py", "--checkpoints", *(out_dir / cfg.name / "best.pt" for cfg in members),
                     "--out", out_dir / f"{name}.json"):
            failed.append(name)

    print("\n=== summary ===", flush=True)
    if not run("summarise.py", "--runs", out_dir, "--out", out_dir / "results.csv"):
        failed.append("summarise")
    if failed:
        sys.exit(f"\nFailed: {', '.join(failed)}\nRun this script again to retry them.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--dry-run", action="store_true", help="list the runs without starting them")
    args, extra_flags = parser.parse_known_args()
    try:
        main(args.dry_run, extra_flags)
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to continue from here.")
