"""End-to-end check on a tiny synthetic VOC dataset (no download, runs on CPU in a minute or two).

    python tests/smoke_test.py
"""

import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate  # noqa: E402
import train  # noqa: E402
import visualise  # noqa: E402
from config import Config  # noqa: E402
from model import UAERNet, expert_disagreement  # noqa: E402

TINY = dict(backbone="convnext_atto", pretrained=False, epochs=2, batch_size=4,
            num_workers=0, warmup_epochs=1, n_folds=3, val_fraction=0.25)

VOC_XML = """<annotation><filename>{name}.jpg</filename><object><name>{label}</name>
<bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin><xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object></annotation>"""


def make_fake_voc(root: Path, n=36):
    rng = np.random.default_rng(0)
    (root / "Annotations").mkdir(parents=True)
    (root / "JPEGImages").mkdir()
    for i in range(n):
        label = int(i % 3 != 0)  # ~2:1 malignant:benign, like TN5000
        img = rng.normal(80, 20, (300, 400)).clip(0, 255)
        x0, y0 = rng.integers(40, 200), rng.integers(40, 140)
        img[y0:y0 + 80, x0:x0 + 100] += 60 if label else -40  # nodule brightness depends on class
        Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(root / "JPEGImages" / f"img{i}.jpg")
        (root / "Annotations" / f"img{i}.xml").write_text(
            VOC_XML.format(name=f"img{i}", label=label, x0=x0, y0=y0, x1=x0 + 100, y1=y0 + 80)
        )


def check_routing():
    x = torch.randn(2, 3, 288, 288)
    for routing in ("static", "learned", "uncertainty"):
        model = UAERNet(Config(**TINY, routing=routing)).eval()
        out = model(x)
        assert out["logits"].shape == (2, 2)
        assert out["weights"].shape == (2, 9, 4)
        assert torch.allclose(out["weights"].sum(-1), torch.ones(2, 9))
        if routing == "static":
            assert torch.allclose(out["weights"], torch.full_like(out["weights"], 0.25))

    # lambda = 0 must reduce uncertainty routing to plain learned routing
    torch.manual_seed(0)
    learned = UAERNet(Config(**TINY, routing="learned")).eval()
    uncertain = UAERNet(Config(**TINY, routing="uncertainty", lam=0.0)).eval()
    uncertain.load_state_dict(learned.state_dict())
    assert torch.allclose(learned(x)["logits"], uncertain(x)["logits"], atol=1e-5)

    # identical experts -> zero disagreement; normalised measures stay in [0, 1]
    same = torch.randn(2, 9, 1, 2).expand(2, 9, 4, 2)
    for measure in ("mutual_info", "prob_var", "logit_var"):
        assert expert_disagreement(same, measure).abs().max() < 1e-5
        u = expert_disagreement(torch.randn(2, 9, 4, 2) * 5, measure)
        assert u.min() >= 0 and (measure == "logit_var" or u.max() <= 1)
    print("routing checks passed")


def check_pipeline(tmp: Path):
    data = tmp / "voc"
    make_fake_voc(data)
    for routing in ("static", "uncertainty"):
        train.main(Config(**TINY, data_root=str(data), routing=routing, out_dir=str(tmp / "runs")))
    for seed in (0, 1):  # two single-head members for the deep-ensemble path
        train.main(Config(**TINY, data_root=str(data), num_experts=1, grid=1, aux_weight=0,
                          routing="static", seed=seed, run_name=f"single_f0_s{seed}", out_dir=str(tmp / "runs")))

    ckpt = str(tmp / "runs/uncertainty_f0_s0/best.pt")
    evaluate.main(Namespace(checkpoints=[ckpt], data_root=None, batch_size=8, out=None))
    members = [str(tmp / f"runs/single_f0_s{s}/best.pt") for s in (0, 1)]
    evaluate.main(Namespace(checkpoints=members, data_root=None, batch_size=8, out=None))
    visualise.main(Namespace(checkpoint=ckpt, n=3, pick="uncertain", data_root=None, out=str(tmp / "routing.png")))
    assert (tmp / "routing.png").exists()
    print("pipeline checks passed")


if __name__ == "__main__":
    check_routing()
    with tempfile.TemporaryDirectory() as tmp:
        check_pipeline(Path(tmp))
