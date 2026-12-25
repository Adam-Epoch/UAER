"""Routing figures in the style of the paper's Fig. 2. For each image, left to right:
input crop with its window grid, hard expert assignment, expert disagreement,
and the routing weight of the image's dominant expert.

    python visualise.py --checkpoint runs/uncertainty_f0_s0/best.pt --pick uncertain --n 6
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from data import CLASS_NAMES, ThyroidDataset
from evaluate import test_records
from model import load_checkpoint
from train import get_device


@torch.no_grad()
def routing_maps(model, x, grid):
    """Per-window maps for one image (each M x M) plus its malignancy probability."""
    out = model(x.unsqueeze(0))
    weights = out["weights"][0].cpu()                       # (W, E)
    hard = weights.argmax(-1)
    dominant = int(hard.mode().values)
    to_grid = lambda t: t.reshape(grid, grid).numpy()
    return {
        "hard": to_grid(hard),
        "disagreement": to_grid(out["uncertainty"][0].cpu()),
        "dominant_weight": to_grid(weights[:, dominant]),
        "dominant": dominant,
        "prob": out["logits"][0].softmax(-1)[1].item(),
    }


def pick_indices(model, dataset, n, how, device):
    if how == "random":
        return np.random.default_rng(0).choice(len(dataset), size=min(n, len(dataset)), replace=False)
    with torch.no_grad():
        scores = [model(dataset[i][0].unsqueeze(0).to(device))["uncertainty"].mean().item() for i in range(len(dataset))]
    order = np.argsort(scores)
    return order[-n:][::-1] if how == "uncertain" else order[:n]


def main(args):
    device = get_device()
    model, cfg, _ = load_checkpoint(args.checkpoint, device)
    dataset = ThyroidDataset(test_records(cfg, args.data_root), cfg.img_size, cfg.crop_margin)
    indices = pick_indices(model, dataset, args.n, args.pick, device)

    fig, axes = plt.subplots(len(indices), 4, figsize=(12, 3 * len(indices)), squeeze=False)
    for row, i in zip(axes, indices):
        x, label, _ = dataset[i]
        maps = routing_maps(model, x.to(device), cfg.grid)
        crop = np.asarray(dataset.load_crop(i).resize((cfg.img_size, cfg.img_size)))

        row[0].imshow(crop)
        for k in range(1, cfg.grid):                         # draw the window grid
            row[0].axhline(k * cfg.img_size / cfg.grid, color="yellow", lw=0.8)
            row[0].axvline(k * cfg.img_size / cfg.grid, color="yellow", lw=0.8)
        row[0].set_title(f"GT {CLASS_NAMES[label]}  |  p(malignant) {maps['prob']:.2f}", fontsize=9)

        panels = [
            ("hard", "Expert assignment", dict(cmap="tab10", vmin=0, vmax=9)),
            ("disagreement", "Disagreement", dict(cmap="magma", vmin=0)),
            ("dominant_weight", f"Weight of expert {maps['dominant']}", dict(cmap="viridis", vmin=0, vmax=1)),
        ]
        for ax, (key, title, style) in zip(row[1:], panels):
            im = ax.imshow(maps[key], **style)
            ax.set_title(title, fontsize=9)
            if key == "hard":
                for (r, c), e in np.ndenumerate(maps[key]):
                    ax.text(c, r, str(e), ha="center", va="center", color="white", fontsize=11)
            else:
                fig.colorbar(im, ax=ax, fraction=0.046)
        for ax in row:
            ax.set_xticks([]), ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--pick", choices=("uncertain", "confident", "random"), default="uncertain")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out", default="routing.png")
    main(parser.parse_args())
