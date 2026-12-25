"""Training loss: cross-entropy on the fused prediction, plus a per-expert term
that keeps the experts different from one another.

Why the extra term: the experts share a backbone and see the same window features.
Trained only through the fused output they drift towards the same function, their
disagreement goes to ~0 and uncertainty-aware routing has nothing to work with.

Each expert gets its own loss, but only on a FIXED subset of the training images
(`make_expert_mask`), as in bagging. The images an expert never learns from are
exactly where it will disagree with the others. (A fresh random mask every step
would not work: over many epochs every expert would still see every image.)
"""

import torch
import torch.nn.functional as F


def make_expert_mask(n_images, n_experts, p, seed=0) -> torch.Tensor:
    """(n_images, n_experts) 0/1 table: which training images each expert learns from."""
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(n_images, n_experts, generator=g) < p).float()
    mask[torch.arange(n_images), torch.randint(n_experts, (n_images,), generator=g)] = 1  # no image left out entirely
    return mask


def uaer_loss(out, y, cfg, class_weights=None, expert_mask=None):
    """expert_mask: (B, E) rows of make_expert_mask for this batch; None means every expert sees every image."""
    main = F.cross_entropy(out["logits"], y, weight=class_weights, label_smoothing=cfg.label_smoothing)
    if cfg.aux_weight == 0 or cfg.num_experts == 1:
        return main

    expert_logits = out["expert_logits"].mean(1)             # each expert's image-level logits: (B, E, C)
    B, E, C = expert_logits.shape
    per_expert = F.cross_entropy(
        expert_logits.reshape(B * E, C), y.repeat_interleave(E), weight=class_weights, reduction="none"
    ).view(B, E)

    mask = torch.ones_like(per_expert) if expert_mask is None else expert_mask
    aux = (per_expert * mask).sum() / mask.sum().clamp_min(1)
    return main + cfg.aux_weight * aux
