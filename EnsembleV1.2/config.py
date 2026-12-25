"""Experiment configuration. Every field can be overridden from the command line,
e.g. `python train.py --routing static --fold 2 --seed 1`."""

import argparse
from dataclasses import dataclass, fields

ROUTINGS = ("static", "learned", "uncertainty")
UNCERTAINTIES = ("mutual_info", "prob_var", "logit_var")
WINDOW_AGGS = ("mean", "confidence")


@dataclass
class Config:
    # --- data ---
    data_root: str = "G:/Uni work (Bup-5.1.26)/Year 4/UAER/Data/Dataset1_Thyroid_nodules"
    img_size: int = 288          # 288 px -> 9x9 ConvNeXt feature map -> exact 3x3 windows
    crop_margin: float = 0.2     # padding added on each side of the nodule box (fraction of box size)
    n_folds: int = 5
    fold: int = 0
    val_fraction: float = 0.15   # taken from the training folds, used for early stopping
    num_workers: int = 4

    # --- model ---
    backbone: str = "convnext_tiny.fb_in1k"
    pretrained: bool = True
    num_classes: int = 2
    num_experts: int = 4
    grid: int = 3                # windows per side (M); grid=1 means one global window
    head_hidden: int = 256
    head_dropout: float = 0.2
    drop_path: float = 0.3           # stochastic depth in the backbone (regularisation)
    routing: str = "uncertainty"     # static | learned | uncertainty
    uncertainty: str = "mutual_info" # mutual_info | prob_var | logit_var (the paper's choice)
    tau0: float = 1.0                # base routing temperature
    lam: float = 1.0                 # how strongly disagreement softens routing (lambda)
    window_agg: str = "mean"         # mean (paper) | confidence (down-weights uncertain windows)

    # --- loss ---
    aux_weight: float = 0.3      # per-expert loss that keeps the experts from collapsing
    bootstrap_p: float = 0.6     # fraction of training images each expert learns from (fixed per expert)
    label_smoothing: float = 0.0 # >0 distorts calibration metrics
    class_weighted: bool = True

    # --- optimisation ---
    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-3             # heads and router
    backbone_lr: float = 5e-5
    weight_decay: float = 0.1
    warmup_epochs: int = 3       # backbone frozen while heads and router settle
    patience: int = 7            # epochs without improvement before stopping
    select_on: str = "nll"       # nll (catches overconfidence) | auroc - checkpoint selection
    seed: int = 0
    out_dir: str = "runs"
    run_name: str = ""           # defaults to "<routing>_f<fold>_s<seed>"

    def __post_init__(self):
        _check("routing", self.routing, ROUTINGS)
        _check("uncertainty", self.uncertainty, UNCERTAINTIES)
        _check("window_agg", self.window_agg, WINDOW_AGGS)
        _check("select_on", self.select_on, ("nll", "auroc"))

    @property
    def name(self) -> str:
        return self.run_name or f"{self.routing}_f{self.fold}_s{self.seed}"


def _check(field, value, options):
    if value not in options:
        raise ValueError(f"{field} must be one of {options}, got {value!r}")


def _str2bool(text: str) -> bool:
    return text.lower() in {"1", "true", "yes", "y"}


def parse_config(argv=None) -> Config:
    parser = argparse.ArgumentParser(description="Train a UAER model on TN5000")
    for f in fields(Config):
        arg_type = _str2bool if isinstance(f.default, bool) else type(f.default)
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=arg_type, default=f.default)
    return Config(**vars(parser.parse_args(argv)))
