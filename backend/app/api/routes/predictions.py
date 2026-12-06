from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from app.core.config import Settings, get_settings
from app.core.security import read_validated_image
from app.schemas.tabular import TabularInput, TabularOutput

router = APIRouter(prefix="/predictions", tags=["predictions"])
DISCLAIMER = ("Educational and research prototype. Not a medical diagnostic tool. Outputs may be "
              "inaccurate, biased, or unreliable and must not be used for medical decisions.")

@router.post("/tabular", response_model=TabularOutput)
def predict_tabular(body: TabularInput):
    from ml.tabular.explain import explain
    from ml.tabular.predict import TabularModelNotReady, predict
    rec = body.model_dump()
    try:
        out = predict(rec)
    except TabularModelNotReady as e:
        raise HTTPException(503, str(e))
    return {**out, "explanation": explain(rec), "disclaimer": DISCLAIMER}

def _image_model():
    try:
        from ml.image import predict as p
        p.load()
        return p
    except ImportError:
        raise HTTPException(503, "PyTorch is not installed. Run: pip install -r requirements-image.txt")
    except Exception as e:
        if e.__class__.__name__ == "ImageModelNotReady":
            raise HTTPException(503, str(e))
        raise

@router.post("/mri")
async def predict_mri(file: UploadFile = File(...), s: Settings = Depends(get_settings)):
    data = await read_validated_image(file, s.max_upload_mb)
    p = _image_model()
    return {**p.predict(data), "disclaimer": DISCLAIMER}

@router.post("/mri/gradcam")
async def mri_gradcam(file: UploadFile = File(...), s: Settings = Depends(get_settings)):
    data = await read_validated_image(file, s.max_upload_mb)
    _image_model()
    from ml.image.gradcam import gradcam
    return {**gradcam(data), "disclaimer": DISCLAIMER}
