from fastapi import APIRouter
from app.services import dataset_service as ds
router = APIRouter(prefix="/datasets", tags=["datasets"])

@router.get("/overview")
def overview(): return ds.overview()

@router.get("/image/classes")
def image_classes(): return ds.image_classes()

@router.get("/tabular/schema")
def tabular_schema(): return ds.tabular_schema()

@router.get("/tabular/statistics")
def tabular_statistics(): return ds.tabular_statistics()
