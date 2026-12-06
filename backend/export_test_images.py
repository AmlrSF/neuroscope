"""Export the TEST images listed in splits.csv into data/test_images/<ClassName>/

Put this file in backend/ (same level as the ml/ and app/ folders) and run from there:
    python export_test_images.py

It also prints how many images each class has in train / val / test, so you can see
why a folder has few (or many) files.
"""
import shutil
from pathlib import Path

import pandas as pd

from ml.common import ARTIFACTS_DIR, DATA_DIR

csv = ARTIFACTS_DIR / "image" / "splits.csv"
if not csv.exists():
    raise SystemExit(f"Not found: {csv}\nTrain first:  python -m ml.image.train")

df = pd.read_csv(csv)
print("Images per class and split (from splits.csv):")
print(pd.crosstab(df["class"], df["split"], margins=True), "\n")

test = df[df["split"] == "test"]
out = DATA_DIR / "test_images"
if out.exists():
    shutil.rmtree(out)  # start clean, so no old files stay mixed in

missing = 0
for _, r in test.iterrows():
    src = Path(r["path"])
    if not src.exists():
        missing += 1
        continue
    dest = out / r["class"]
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / src.name
    i = 1
    while target.exists():  # same file name twice -> never overwrite
        target = dest / f"{src.stem}_{i}{src.suffix}"
        i += 1
    shutil.copy2(src, target)

print(f"Test images expected (splits.csv): {len(test)}")
print(f"Source files not found on this PC : {missing}")
print(f"Copied to: {out}\n")
for c in sorted(p.name for p in out.glob("*") if p.is_dir()):
    n = sum(1 for f in (out / c).iterdir() if f.is_file())
    print(f"  {c:20s} {n}")
