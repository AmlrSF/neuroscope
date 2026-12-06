from __future__ import annotations
import io
from functools import lru_cache
import torch
from PIL import Image
from ml.common import ARTIFACTS_DIR, read_json
from ml.image.dataset import build_transforms
from ml.image.model import build_model

DIR = ARTIFACTS_DIR / "image"

class ImageModelNotReady(RuntimeError):
    pass

@lru_cache(maxsize=1)
def load():
    ck = DIR / "best.pt"
    if not ck.exists():
        raise ImageModelNotReady("MRI model not trained. Run: python -m ml.image.train")
    state = torch.load(ck, map_location="cpu")
    model = build_model(state["architecture"], len(state["class_names"]), pretrained=False)
    model.load_state_dict(state["state_dict"]); model.eval()
    _, tf = build_transforms(state["image_size"])
    return model, state["class_names"], tf, read_json(DIR / "metrics.json") or {}

def clear_cache() -> None:
    load.cache_clear()

def preprocess(data: bytes):
    model, names, tf, _ = load()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return img, tf(img).unsqueeze(0)

@torch.no_grad()
def predict(data: bytes) -> dict:
    model, names, _, meta = load()
    _, x = preprocess(data)
    probs = torch.softmax(model(x), 1)[0].tolist()
    k = max(range(len(probs)), key=probs.__getitem__)
    return {"probabilities": dict(zip(names, probs)), "predicted_class": names[k],
            "confidence": probs[k], "model": meta.get("architecture"), "model_version": meta.get("version")}
