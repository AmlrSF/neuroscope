from fastapi import APIRouter, Depends
from ml.common import ARTIFACTS_DIR, read_json
from app.core.security import require_api_key

router = APIRouter(prefix="/models", tags=["models"])

def _meta(kind: str):
    return read_json(ARTIFACTS_DIR / kind / "metrics.json")

@router.get("/status")
def status():
    out = {}
    for kind, ckpt in (("image", "best.pt"), ("tabular", "pipeline.joblib")):
        m = _meta(kind)
        out[kind] = {"trained": (ARTIFACTS_DIR / kind / ckpt).exists(),
                     "version": m and m.get("version"),
                     "model": m and (m.get("best_model") or m.get("architecture"))}
    return out

@router.get("/metrics")
def metrics():
    return {"image": _meta("image"), "tabular": _meta("tabular")}

@router.get("/versions")
def versions():
    return {k: ([{"version": m["version"], "model": m.get("best_model") or m.get("architecture")}] if m else [])
            for k, m in (("image", _meta("image")), ("tabular", _meta("tabular")))}

@router.post("/reload", dependencies=[Depends(require_api_key)])
def reload_models():
    """Call after retraining so the running API picks up new artifacts."""
    from ml.tabular import predict as tp
    tp.clear_cache()
    try:
        from ml.image import predict as ip
        ip.clear_cache()
    except ImportError:
        pass
    return {"reloaded": True}
