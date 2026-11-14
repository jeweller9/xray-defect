import io
import time
from contextlib import asynccontextmanager
from typing import Dict

import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from prometheus_fastapi_instrumentator import Instrumentator

from src.inference import DefectPredictor
from src.eval import CLASSES

# Global predictor instance
predictor: DefectPredictor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on startup
    global predictor
    print("Loading model...")
    predictor = DefectPredictor("models/efficientnet_b0_B_prime.pt")
    print("Model loaded successfully.")
    yield
    # Cleanup on shutdown
    del predictor

app = FastAPI(
    title="X-Ray Defect Detection API",
    description="MLOps service for detecting defects in X-ray images.",
    version="1.0.0",
    lifespan=lifespan
)

# Add Prometheus metrics (available at /metrics)
Instrumentator().instrument(app).expose(app)

@app.get("/health")
async def health():
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model": "efficientnet_b0_B_prime"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # 1. Read image
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")
    
    # 2. Run inference
    start_time = time.time()
    try:
        result = predictor.predict(image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
    
    latency_ms = (time.time() - start_time) * 1000
    result["latency_ms"] = round(latency_ms, 2)
    
    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
