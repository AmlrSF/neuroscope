"""Shared paths and helpers for all ML code."""
from __future__ import annotations
import json, random
from pathlib import Path

import numpy as np

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
# repo root locally (neuroscope/); inside Docker the data dir is mounted at /app/data
_candidates = [BACKEND_DIR.parent / "data", BACKEND_DIR / "data"]
DATA_DIR = next((p for p in _candidates if p.exists()), _candidates[0])
ARTIFACTS_DIR = ML_DIR / "artifacts"
CONFIGS_DIR = ML_DIR / "configs"
TABULAR_CSV = DATA_DIR / "raw" / "tabular" / "alzheimers_disease_data.csv"
IMAGE_DIR = DATA_DIR / "raw" / "images"

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
