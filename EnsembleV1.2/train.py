"""Train one model on one fold, then evaluate it on that fold's test split.

    python train.py --routing uncertainty --fold 0 --seed 0
    python train.py --routing static      --fold 0 --seed 0
    python train.py --routing learned     --fold 0 --seed 0   # lambda = 0 ablation

Outputs go to runs/<name>/: best.pt, metrics.json, test_predictions.csv, history.csv
"""

import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from config import Config, parse_config
from data import make_loaders
from losses import make_expert_mask, uaer_loss
from metrics import evaluate_predictions, youden_threshold
from model import UAERNet, load_checkpoint, save_checkpoint


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, loader, device) -> dict:
    """Malignancy probability, label and per-image uncertainty for every image in `loader`."""
    model.eval()
    rows = {"prob": [], "label": [], "uncertainty": [], "entropy": []}
    for x, y, _ in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x.to(device))
        probs = out["logits"].float().softmax(-1)
        rows["prob"].append(probs[:, 1].cpu())
        rows["label"].append(y)
        rows["uncertainty"].append(out["uncertainty"].float().mean(1).cpu())  # mean expert disagreement
        rows["entropy"].append(-(probs * probs.clamp_min(1e-8).log()).sum(-1).cpu())
    return {k: torch.cat(v).numpy() for k, v in rows.items()}


def nll(prob_malignant, labels) -> float:
    """Mean negative log-likelihood of the true class: low only if the model is right AND calibrated."""
    p_true = np.where(labels == 1, prob_malignant, 1 - prob_malignant)
    return float(-np.log(np.clip(p_true, 1e-7, 1)).mean())


def train_one_epoch(model, loader, optimiser, scaler, cfg, class_weights, expert_mask, device) -> dict:
    model.train()
    total_loss, total_nll, total_u, n = 0.0, 0.0, 0.0, 0
    for x, y, idx in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x)
            loss = uaer_loss(out, y, cfg, class_weights, expert_mask[idx].to(device))
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        total_loss += loss.item() * len(y)
        total_nll += F.cross_entropy(out["logits"].float(), y).item() * len(y)  # comparable with val NLL
        total_u += out["uncertainty"].mean().item() * len(y)
        n += len(y)
    # Watch disagreement: if it falls to ~0 the experts have collapsed into one.
    return {"loss": total_loss / n, "train_nll": total_nll / n, "disagreement": total_u / n}


def main(cfg: Config):
    set_seed(cfg.seed)
    device = get_device()
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    loaders, class_weights = make_loaders(cfg)
    class_weights = class_weights.to(device) if cfg.class_weighted else None

    model = UAERNet(cfg).to(device)
    optimiser = torch.optim.AdamW(model.param_groups(), weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    expert_mask = make_expert_mask(len(loaders["train"].dataset), cfg.num_experts, cfg.bootstrap_p, cfg.seed)

    best_score, epochs_without_gain, history = -np.inf, 0, []
    for epoch in range(cfg.epochs):
        model.set_backbone_trainable(epoch >= cfg.warmup_epochs)
        stats = train_one_epoch(model, loaders["train"], optimiser, scaler, cfg, class_weights, expert_mask, device)
        scheduler.step()

        val = predict(model, loaders["val"], device)
        stats.update(epoch=epoch, val_nll=nll(val["prob"], val["label"]),
                     val_auroc=roc_auc_score(val["label"], val["prob"]))
        history.append(stats)
        # Overfitting shows up as train NLL falling while val NLL rises.
        print(f"epoch {epoch:3d}  train NLL {stats['train_nll']:.4f}  val NLL {stats['val_nll']:.4f}  "
              f"val AUROC {stats['val_auroc']:.4f}  disagreement {stats['disagreement']:.4f}")

        score = -stats["val_nll"] if cfg.select_on == "nll" else stats["val_auroc"]
        if score > best_score:
            best_score, epochs_without_gain = score, 0
            save_checkpoint(run_dir / "best.pt", model, youden_threshold(val["prob"], val["label"]))
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= cfg.patience:
                print(f"Early stopping after epoch {epoch}")
                break

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    # Test with the best checkpoint and the threshold chosen on validation data.
    model, _, threshold = load_checkpoint(run_dir / "best.pt", device)
    test = predict(model, loaders["test"], device)
    metrics = evaluate_predictions(test["prob"], test["label"], test["uncertainty"], threshold)
    metrics["error_auroc_entropy"] = evaluate_predictions(
        test["prob"], test["label"], test["entropy"], threshold
    )["error_auroc"]
    metrics = {k: float(v) for k, v in metrics.items()}

    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(test).to_csv(run_dir / "test_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main(parse_config())
