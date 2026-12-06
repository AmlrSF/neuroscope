"""Scan the MRI folders, check quality, and build leakage-aware splits.

Expected layout:  data/raw/images/<ClassName>/*.jpg   (4 class folders)
If the download has one extra wrapper folder (e.g. Alzheimer_MRI_4_classes_dataset/),
it is detected automatically.

LEAKAGE WARNING: this Kaggle set has no patient IDs and is augmented/upsampled, so
slices from the same person or augmented copies of one image can land in different splits.
We reduce (not eliminate) the risk: exact duplicates (MD5) are dropped and visually
near-identical images (64-bit difference hash) are kept in the SAME split. Reported metrics
are therefore still likely optimistic.
"""
from __future__ import annotations
import hashlib
from pathlib import Path

import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from ml.common import IMAGE_DIR

EXTS = {".jpg", ".jpeg", ".png"}

def find_root(root: Path = IMAGE_DIR, class_names: list[str] | None = None) -> Path:
    class_names = class_names or ["NonDemented"]
    for cand in [root, *[p for p in root.glob("*") if p.is_dir()]]:
        if all((cand / c).is_dir() for c in class_names[:1]):
            return cand
    raise FileNotFoundError(f"No class folders found under {root}. See README 'Dataset placement'.")

def dhash(img: Image.Image) -> str:
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return "".join("1" if b else "0" for b in bits)

def scan(class_names: list[str], root: Path | None = None) -> tuple[pd.DataFrame, dict]:
    root = find_root(root or IMAGE_DIR, class_names)
    rows, corrupt = [], []
    for ci, cname in enumerate(class_names):
        for p in sorted((root / cname).rglob("*")):
            if p.suffix.lower() not in EXTS:
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    w, h = im.size
                    d = dhash(im)
                md5 = hashlib.md5(p.read_bytes()).hexdigest()
                rows.append({"path": str(p), "label": ci, "class": cname,
                             "width": w, "height": h, "md5": md5, "dhash": d})
            except Exception as exc:
                corrupt.append({"path": str(p), "error": str(exc)})
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No readable images in {root}")
    n_before = len(df)
    df = df.drop_duplicates("md5").reset_index(drop=True)
    df["group"] = pd.factorize(df["dhash"])[0]
    report = {
        "root": str(root), "total_found": n_before + len(corrupt), "corrupt": len(corrupt),
        "corrupt_files": corrupt[:20], "exact_duplicates_removed": n_before - len(df),
        "usable": len(df), "near_duplicate_groups_with_multiple_images":
            int((df.groupby("group").size() > 1).sum()),
        "class_counts": df["class"].value_counts().reindex(class_names).fillna(0).astype(int).to_dict(),
        "image_sizes": {f"{w}x{h}": int(n) for (w, h), n in
                        df.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).items()},
    }
    return df, report

def make_splits(df: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    df = df.copy(); df["split"] = "train"
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sgkf.split(df, df["label"], df["group"]))
    df.loc[df.index[test_idx], "split"] = "test"
    rest = df.iloc[rest_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=n_folds - 1, shuffle=True, random_state=seed)
    _, val_rel = next(sgkf2.split(rest, rest["label"], rest["group"]))
    df.loc[rest.index[val_rel], "split"] = "val"
    return df

def build_transforms(size: int):
    from torchvision import transforms as T
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = T.Compose([T.Resize((size, size)), T.RandomRotation(10),
                          T.RandomAffine(0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                          T.ColorJitter(brightness=0.1, contrast=0.1), T.ToTensor(), norm])
    eval_tf = T.Compose([T.Resize((size, size)), T.ToTensor(), norm])
    return train_tf, eval_tf

try:  # module-level class so Windows multiprocessing can pickle it
    from torch.utils.data import Dataset as _Base
except ImportError:  # lets scan()/make_splits() work without torch installed
    _Base = object

class MRIDataset(_Base):
    def __init__(self, frame: pd.DataFrame, transform):
        self.paths, self.labels, self.tf = frame["path"].tolist(), frame["label"].tolist(), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")  # consistent RGB for grayscale scans
        return self.tf(img), self.labels[i]

def get_dataset_class():
    return MRIDataset