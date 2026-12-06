import io
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from app.main import app
from ml.common import ARTIFACTS_DIR, TABULAR_CSV

client = TestClient(app)

tabular_ready = (ARTIFACTS_DIR / "tabular" / "pipeline.joblib").exists()
mri_ready = (ARTIFACTS_DIR / "image" / "best.pt").exists()

needs_tabular_model = pytest.mark.skipif(not tabular_ready, reason="run: python -m ml.tabular.train")
needs_mri_model = pytest.mark.skipif(not mri_ready, reason="run: python -m ml.image.train")
only_without_mri_model = pytest.mark.skipif(mri_ready, reason="MRI model is trained; see the 200 test")

def sample_row():
    from ml.tabular.preprocessing import FEATURES
    row = pd.read_csv(TABULAR_CSV).iloc[0]
    out = {f: row[f].item() for f in FEATURES}
    for k, v in out.items():
        if isinstance(v, float) and v.is_integer() and k in ("Age", "SystolicBP", "DiastolicBP"):
            out[k] = int(v)
    return out

def png_bytes(size=(64, 64)):
    b = io.BytesIO(); Image.new("L", size, 120).save(b, format="PNG"); return b.getvalue()

def test_health():
    assert client.get("/api/health").json()["status"] == "ok"

def test_datasets_overview_marks_unpaired():
    r = client.get("/api/datasets/overview").json()
    assert r["paired"] is False and r["tabular"]["rows"] == 2149

def test_tabular_schema_excludes_ids():
    s = client.get("/api/datasets/tabular/schema").json()
    assert "PatientID" not in s["model_features"] and len(s["model_features"]) == 32

@needs_tabular_model
def test_tabular_prediction():
    r = client.post("/api/predictions/tabular", json=sample_row())
    assert r.status_code == 200, r.text
    j = r.json()
    assert abs(sum(j["probabilities"].values()) - 1) < 1e-6
    assert "not a medical diagnostic tool" in j["disclaimer"].lower()
    assert j["explanation"]["contributions"]

def test_tabular_rejects_bad_input():
    bad = sample_row(); bad["MMSE"] = 99
    assert client.post("/api/predictions/tabular", json=bad).status_code == 422
    extra = sample_row(); extra["PatientID"] = 1
    assert client.post("/api/predictions/tabular", json=extra).status_code == 422

def test_upload_rejects_non_image():
    r = client.post("/api/predictions/mri", files={"file": ("x.png", b"hello", "image/png")})
    assert r.status_code == 400

def test_upload_rejects_wrong_type():
    r = client.post("/api/predictions/mri", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415

def test_upload_rejects_tiny_image():
    r = client.post("/api/predictions/mri", files={"file": ("x.png", png_bytes((8, 8)), "image/png")})
    assert r.status_code == 400

@only_without_mri_model
def test_valid_upload_without_model_gives_503():
    r = client.post("/api/predictions/mri", files={"file": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 503   # model not trained / torch missing -> clear message, no crash

@needs_mri_model
def test_mri_prediction_returns_four_probabilities():
    r = client.post("/api/predictions/mri", files={"file": ("x.png", png_bytes((176, 208)), "image/png")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["probabilities"]) == 4
    assert abs(sum(j["probabilities"].values()) - 1) < 1e-4
    assert "not a medical diagnostic tool" in j["disclaimer"].lower()

def test_reload_requires_api_key():
    assert client.post("/api/models/reload").status_code == 401

def test_models_status():
    s = client.get("/api/models/status").json()
    assert set(s) == {"image", "tabular"}