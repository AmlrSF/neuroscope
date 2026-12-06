from __future__ import annotations
from functools import lru_cache
import pandas as pd
from ml.common import ARTIFACTS_DIR, IMAGE_DIR, TABULAR_CSV, read_json
from ml.tabular.preprocessing import CATEGORICAL, EXCLUDED, FEATURES, TARGET

EXPECTED_CLASSES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]

@lru_cache(maxsize=1)
def _df() -> pd.DataFrame | None:
    return pd.read_csv(TABULAR_CSV) if TABULAR_CSV.exists() else None

def tabular_schema() -> dict:
    df = _df()
    if df is None:
        return {"available": False, "detail": f"CSV not found at {TABULAR_CSV}"}
    return {"available": True, "rows": len(df), "target": TARGET, "excluded_from_model": EXCLUDED,
            "model_features": FEATURES, "categorical": CATEGORICAL,
            "columns": [{"name": c, "dtype": str(df[c].dtype), "n_unique": int(df[c].nunique()),
                         "missing": int(df[c].isna().sum())} for c in df.columns]}

def tabular_statistics() -> dict:
    df = _df()
    if df is None:
        return {"available": False}
    num = df.select_dtypes("number").drop(columns=["PatientID"])
    corr = num.corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
    return {"available": True, "rows": len(df),
            "target_distribution": {str(k): int(v) for k, v in df[TARGET].value_counts().items()},
            "missing_total": int(df.isna().sum().sum()),
            "describe": num.describe().T.round(3).reset_index().rename(columns={"index": "column"}).to_dict("records"),
            "correlation_with_target": {k: round(float(v), 4) for k, v in corr.items()},
            "note": "Feature distributions look near-uniform, which suggests synthetic data."}

def image_classes() -> dict:
    ds_report = read_json(ARTIFACTS_DIR / "image" / "dataset_report.json")
    counts = {}
    roots = [IMAGE_DIR, *[p for p in IMAGE_DIR.glob("*") if p.is_dir()]] if IMAGE_DIR.exists() else []
    for root in roots:
        if (root / EXPECTED_CLASSES[0]).is_dir():
            for c in EXPECTED_CLASSES:
                d = root / c
                counts[c] = sum(1 for f in d.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"}) if d.is_dir() else 0
            break
    return {"available": bool(counts), "class_names": EXPECTED_CLASSES, "raw_counts": counts,
            "total": sum(counts.values()), "scan_report": ds_report,
            "note": "Augmented/upsampled set without patient IDs; split leakage is possible."}

def overview() -> dict:
    t, i = tabular_statistics(), image_classes()
    return {"tabular": {"available": t["available"], "rows": t.get("rows"),
                        "target_distribution": t.get("target_distribution")},
            "image": {"available": i["available"], "total": i["total"], "raw_counts": i["raw_counts"]},
            "paired": False,
            "pairing_note": "The MRI and tabular datasets are NOT paired by subject, so results are "
                            "independent research outputs and are never combined into one score."}
