"""UAER: a ConvNeXt backbone whose feature map is split into M x M windows, each
classified by E expert heads and fused by a router.

routing="static"       uniform average of the experts (the static-routing baseline)
routing="learned"      softmax(router(z) / tau0)                (ablation: lambda = 0)
routing="uncertainty"  softmax(router(z) / tau0 (1 + lambda u))  (the proposed model)

Shapes: B batch, W = M*M windows, E experts, C classes, D feature channels.
"""

import math
from dataclasses import asdict

import timm
import torch
from torch import nn

from config import Config


class ExpertHead(nn.Module):
    def __init__(self, dim, hidden, num_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, num_classes)
        )

    def forward(self, z):
        return self.net(z)


def entropy(p, dim=-1):
    return -(p * p.clamp_min(1e-8).log()).sum(dim)


def expert_disagreement(expert_logits, measure="mutual_info"):
    """How much the experts disagree in each window: (B, W, E, C) -> (B, W).

    mutual_info and prob_var are scaled to [0, 1]; logit_var (the paper's choice) is unbounded.
    """
    if measure == "logit_var":
        return expert_logits.var(dim=2, unbiased=False).mean(-1)
    probs = expert_logits.softmax(-1)
    if measure == "prob_var":
        return 4 * probs.var(dim=2, unbiased=False).mean(-1)  # a probability's variance is at most 1/4
    if measure == "mutual_info":
        mutual_info = entropy(probs.mean(2)) - entropy(probs).mean(2)
        return mutual_info / math.log(probs.shape[-1])
    raise ValueError(f"Unknown uncertainty measure {measure!r}")


class UAERNet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.backbone = timm.create_model(
            cfg.backbone, pretrained=cfg.pretrained, num_classes=0, drop_path_rate=cfg.drop_path
        )
        dim = self.backbone.num_features
        self.pool = nn.AdaptiveAvgPool2d(cfg.grid)  # average over each window
        self.norm = nn.LayerNorm(dim)
        self.experts = nn.ModuleList(
            ExpertHead(dim, cfg.head_hidden, cfg.num_classes, cfg.head_dropout) for _ in range(cfg.num_experts)
        )
        self.router = None if cfg.routing == "static" else nn.Linear(dim, cfg.num_experts)

    def forward(self, x) -> dict:
        feats = self.backbone.forward_features(x)                         # (B, D, H, W)
        z = self.norm(self.pool(feats).flatten(2).transpose(1, 2))        # (B, W, D)
        expert_logits = torch.stack([f(z) for f in self.experts], dim=2)  # (B, W, E, C)

        # Stop-gradient: the network shouldn't learn to change disagreement just to steer routing.
        u = expert_disagreement(expert_logits, self.cfg.uncertainty).detach()  # (B, W)
        weights = self.route(z, u)                                         # (B, W, E)
        window_logits = (weights.unsqueeze(-1) * expert_logits).sum(2)     # (B, W, C)

        return {
            "logits": self.aggregate(window_logits, u),                    # (B, C)
            "window_logits": window_logits,
            "expert_logits": expert_logits,
            "weights": weights,
            "uncertainty": u,
        }

    def route(self, z, u):
        cfg = self.cfg
        if cfg.routing == "static":
            return torch.full((*u.shape, cfg.num_experts), 1 / cfg.num_experts, device=z.device)
        lam = cfg.lam if cfg.routing == "uncertainty" else 0.0
        tau = cfg.tau0 * (1 + lam * u)                     # high disagreement -> softer routing
        return (self.router(z) / tau.unsqueeze(-1)).softmax(-1)

    def aggregate(self, window_logits, u):
        if self.cfg.window_agg == "mean":
            return window_logits.mean(1)
        window_weights = (-u).softmax(1)                   # confident windows count more
        return (window_weights.unsqueeze(-1) * window_logits).sum(1)

    # ----------------------------------------------------------- training helpers

    def set_backbone_trainable(self, trainable: bool):
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def param_groups(self):
        backbone = list(self.backbone.parameters())
        backbone_ids = {id(p) for p in backbone}
        heads = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": backbone, "lr": self.cfg.backbone_lr},
            {"params": heads, "lr": self.cfg.lr},
        ]


# ---------------------------------------------------------------- checkpoints

def save_checkpoint(path, model: UAERNet, threshold=0.5):
    torch.save({"model": model.state_dict(), "config": asdict(model.cfg), "threshold": threshold}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = Config(**{**ckpt["config"], "pretrained": False})  # weights come from the checkpoint
    model = UAERNet(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg, ckpt.get("threshold", 0.5)
