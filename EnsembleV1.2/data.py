"""TN5000 loading: annotations -> nodule-centred crops -> train/val/test splits.

Two layouts are supported:
  * Pascal VOC (as TN5000 is distributed): <root>/Annotations/*.xml + <root>/JPEGImages/
  * A plain CSV, handy for external sets such as TN3K: <root>/labels.csv with
    columns path,label,xmin,ymin,xmax,ymax (path relative to <root>)
"""

import csv
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

# Class names as they appear in the annotation files -> integer label.
# Check this against your copy of the dataset before the first run.
LABEL_NAMES = {"0": 0, "1": 1, "benign": 0, "malignant": 1}
CLASS_NAMES = ("benign", "malignant")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLIT_SEED = 42  # fixed so every model and seed sees identical folds


@dataclass
class Record:
    path: Path
    label: int
    box: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax


# ---------------------------------------------------------------- annotations

def load_records(root) -> list[Record]:
    root = Path(root)
    records = _from_csv(root) if (root / "labels.csv").exists() else _from_voc(root)
    if not records:
        raise FileNotFoundError(f"No annotated images found under {root}")
    return records


def _from_voc(root: Path) -> list[Record]:
    records = []
    for xml_path in sorted((root / "Annotations").glob("*.xml")):
        ann = ET.parse(xml_path).getroot()
        objects = ann.findall("object")
        if not objects:
            continue
        obj = max(objects, key=lambda o: _box_area(_voc_box(o)))  # several nodules: keep the largest
        name = obj.findtext("name").strip().lower()
        filename = ann.findtext("filename") or xml_path.stem
        records.append(Record(_find_image(root / "JPEGImages", filename), LABEL_NAMES[name], _voc_box(obj)))
    return records


def _from_csv(root: Path) -> list[Record]:
    with open(root / "labels.csv", newline="") as f:
        return [
            Record(
                path=root / row["path"],
                label=LABEL_NAMES[str(row["label"]).strip().lower()],
                box=tuple(float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax")),
            )
            for row in csv.DictReader(f)
        ]


def _voc_box(obj) -> tuple[float, float, float, float]:
    bb = obj.find("bndbox")
    return tuple(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))


def _box_area(box) -> float:
    x0, y0, x1, y1 = box
    return (x1 - x0) * (y1 - y0)


def _find_image(folder: Path, filename: str) -> Path:
    path = folder / filename
    if path.exists():
        return path
    matches = list(folder.glob(f"{Path(filename).stem}.*"))  # XML filename sometimes lacks the extension
    if not matches:
        raise FileNotFoundError(path)
    return matches[0]


# ---------------------------------------------------------------- splits

def split_records(records, n_folds, fold, val_fraction):
    """Stratified k-fold: one fold is the test set, the rest is split into train/val."""
    labels = [r.label for r in records]
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=SPLIT_SEED).split(records, labels)
    train_idx, test_idx = list(folds)[fold]
    train_idx, val_idx = train_test_split(
        train_idx, test_size=val_fraction, stratify=[labels[i] for i in train_idx], random_state=SPLIT_SEED
    )
    pick = lambda idx: [records[i] for i in idx]
    return pick(train_idx), pick(val_idx), pick(test_idx)


def class_weights(records, num_classes=2) -> torch.Tensor:
    """Inverse-frequency weights, so benign and malignant errors cost the same overall."""
    counts = torch.bincount(torch.tensor([r.label for r in records]), minlength=num_classes).float()
    return counts.sum() / (num_classes * counts)


# ---------------------------------------------------------------- images

def crop_nodule(img: Image.Image, box, margin: float) -> Image.Image:
    """Square crop centred on the nodule; PIL pads with black past the image edge."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * (1 + 2 * margin) / 2
    return img.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half)))


class SpeckleNoise(torch.nn.Module):
    """Multiplicative Gaussian noise, a rough stand-in for ultrasound speckle."""

    def __init__(self, std=0.1, p=0.5):
        super().__init__()
        self.std, self.p = std, p

    def forward(self, x):
        if random.random() < self.p:
            x = (x * (1 + self.std * torch.randn_like(x))).clamp(0, 1)
        return x


def build_transform(img_size: int, train: bool):
    to_tensor = [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    normalise = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not train:
        return T.Compose([T.Resize((img_size, img_size)), *to_tensor, normalise])
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        *to_tensor,
        SpeckleNoise(),
        normalise,
    ])


class ThyroidDataset(Dataset):
    def __init__(self, records, img_size=288, crop_margin=0.2, train=False):
        self.records = records
        self.crop_margin = crop_margin
        self.transform = build_transform(img_size, train)

    def __len__(self):
        return len(self.records)

    def load_crop(self, i) -> Image.Image:
        r = self.records[i]
        img = Image.open(r.path).convert("L")
        return crop_nodule(img, r.box, self.crop_margin).convert("RGB")

    def __getitem__(self, i):
        return self.transform(self.load_crop(i)), self.records[i].label, i  # index -> per-expert data mask


def make_loaders(cfg):
    """Returns ({"train", "val", "test"} loaders, class weights from the training split)."""
    records = load_records(cfg.data_root)
    splits = dict(zip(("train", "val", "test"), split_records(records, cfg.n_folds, cfg.fold, cfg.val_fraction)))
    loaders = {
        name: DataLoader(
            ThyroidDataset(recs, cfg.img_size, cfg.crop_margin, train=(name == "train")),
            batch_size=cfg.batch_size,
            shuffle=(name == "train"),
            drop_last=(name == "train"),
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for name, recs in splits.items()
    }
    return loaders, class_weights(splits["train"], cfg.num_classes)
