"""Celery tasks for asynchronous inference."""
import base64
import io
import time
from datetime import datetime
from PIL import Image
from prometheus_client import Histogram, Counter

from api.celery_app import celery_app
from api.db import get_session, Prediction
from src.inference import DefectPredictor

# Worker metrics (Prometheus, B3)
INFERENCE_LATENCY = Histogram('worker_inference_latency_seconds', 'Inference latency in seconds')
INFERENCE_ERRORS = Counter('worker_inference_errors_total', 'Total inference errors')

_predictor: DefectPredictor | None = None

def get_predictor() -> DefectPredictor:
    global _predictor
    if _predictor is None:
        print("[worker] Loading model...")
        _predictor = DefectPredictor("models/efficientnet_b0_B_prime.onnx")
        print("[worker] Model loaded.")
    return _predictor

def _update_status(task_id: str, status: str, **fields):
    session = get_session()
    try:
        pred = session.get(Prediction, task_id)
        if pred is None:
            return
        pred.status = status
        for k, v in fields.items():
            setattr(pred, k, v)
        if status in ("completed", "failed"):
            pred.completed_at = datetime.utcnow()
        session.commit()
    finally:
        session.close()

@celery_app.task(bind=True, name="predict_image")
def predict_image_task(self, task_id: str, image_b64: str, filename: str):
    _update_status(task_id, "processing")
    try:
        image_bytes = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_bytes))
        predictor = get_predictor()

        start = time.time()
        try:
            result = predictor.predict(image)
        except Exception:
            INFERENCE_ERRORS.inc()
            raise
        finally:
            INFERENCE_LATENCY.observe(time.time() - start)

        latency_ms = (time.time() - start) * 1000
        _update_status(
            task_id, "completed",
            class_name=result["class_name"],
            class_id=result["class_id"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            latency_ms=round(latency_ms, 2),
        )
        print(f"[worker] task {task_id} done: {result['class_name']} ({latency_ms:.0f}ms)")
        return {"task_id": task_id, "status": "completed"}
    except Exception as e:
        _update_status(task_id, "failed", error=str(e))
        print(f"[worker] task {task_id} failed: {e}")
        raise
