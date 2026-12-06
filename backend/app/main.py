from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.api.routes import datasets, health, models, predictions
from app.core.config import get_settings

s = get_settings()
app = FastAPI(title="NeuroScope API", version="0.1.0",
              description="Educational/research prototype. Not a medical diagnostic tool.")
app.add_middleware(CORSMiddleware, allow_origins=s.cors_list, allow_methods=["GET", "POST", "PUT", "DELETE"],
                   allow_headers=["*"])
for r in (health.router, datasets.router, predictions.router, models.router):
    app.include_router(r, prefix="/api")

@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
