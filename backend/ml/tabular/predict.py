from __future__ import annotations
from functools import lru_cache
import joblib, pandas as pd
from ml.common import ARTIFACTS_DIR, read_json

DIR = ARTIFACTS_DIR / "tabular"

class TabularModelNotReady(RuntimeError):
    pass

@lru_cache(maxsize=1)
def _load():
    path = DIR / "pipeline.joblib"
    if not path.exists():
        raise TabularModelNotReady("Tabular model not trained. Run: python -m ml.tabular.train")
    return joblib.load(path), read_json(DIR / "schema.json"), read_json(DIR / "metrics.json")

def clear_cache() -> None:
    _load.cache_clear()

def predict(record: dict) -> dict:
    pipe, schema, metrics = _load()
    feats = schema["features"]
    missing = [f for f in feats if f not in record or record[f] is None]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    row = pd.DataFrame([{f: record[f] for f in feats}])
    p1 = float(pipe.predict_proba(row)[0, 1])
    warnings = []
    for col, r in schema["reference_ranges"].items():
        v = float(record[col])
        if v < r["min"] or v > r["max"]:
            warnings.append(f"{col}={v} is outside the training range [{r['min']:.1f}, {r['max']:.1f}].")
    return {
        "probabilities": {"class_0": 1 - p1, "class_1": p1},
        "predicted_class": int(p1 >= 0.5),
        "predicted_label": schema["class_names"][str(int(p1 >= 0.5))],
        "model": metrics["best_model"], "model_version": metrics["version"],
        "warnings": warnings,
    }
