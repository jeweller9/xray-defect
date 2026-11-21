"""Celery tasks for asynchronous inference (reads image from disk)."""

import os
import time
from datetime import datetime
from pathlib import Path

from celery.signals import worker_ready
from PIL import Image
from prometheus_client import Counter, Histogram

from api.celery_app import celery_app
from api.db import Prediction, get_session
from src.inference import DefectPredictor

# Worker metrics (Prometheus, B3)
INFERENCE_LATENCY = Histogram("worker_inference_latency_seconds", "Inference latency in seconds")
INFERENCE_ERRORS = Counter("worker_inference_errors_total", "Total inference errors")

_predictor: DefectPredictor | None = None


class _AlreadyFailed(Exception):
    """Marker to avoid double status update in outer except."""
    pass


def get_predictor() -> DefectPredictor:
    global _predictor
    if _predictor is None:
        print("[worker] Loading model...")
        _predictor = DefectPredictor(os.getenv("MODEL_PATH", "models/efficientnet_b0_grouped.onnx"))
        print("[worker] Model loaded.")
    return _predictor


@worker_ready.connect
def _warmup_model(**kwargs):
    """S10: load model eagerly at worker startup, not on first task.

    If model file is missing, the worker fails fast instead of returning 500
    on the first prediction request.
    """
    try:
        get_predictor()
        print("[worker] Model warmed up successfully")
    except Exception as e:
        print(f"[worker] FATAL: model failed to load at startup: {e}")
        raise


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
def predict_image_task(self, task_id: str, image_path: str, filename: str):
    """Run inference on an image file. Cleans up the file after processing."""
    # S9: idempotency — skip if already completed (re-delivery after acks_late)
    session = get_session()
    try:
        existing = session.get(Prediction, task_id)
        if existing is not None and existing.status == "completed":
            print(f"[worker] task {task_id} already completed, skipping")
            return {"task_id": task_id, "status": "completed", "skipped": True}
    finally:
        session.close()

    _update_status(task_id, "processing")
    try:
        # Load image from shared volume
        try:
            image = Image.open(image_path)
        except Exception as e:
            _update_status(task_id, "failed", error=f"Cannot open image: {e}")
            raise _AlreadyFailed(f"Cannot open image: {e}") from e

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
            task_id,
            "completed",
            class_name=result["class_name"],
            class_id=result["class_id"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            latency_ms=round(latency_ms, 2),
            model_version=os.getenv("MODEL_VERSION", "efficientnet_b0_grouped_v1"),
        )
        print(f"[worker] task {task_id} done: {result['class_name']} ({latency_ms:.0f}ms)")
        return {"task_id": task_id, "status": "completed"}
    except _AlreadyFailed:
        # S8: status already set with the informative error message
        raise  # noqa: B904
    except Exception as e:
        _update_status(task_id, "failed", error=str(e))
        print(f"[worker] task {task_id} failed: {e}")
        raise
    finally:
        # Always clean up the uploaded file
        try:
            Path(image_path).unlink(missing_ok=True)
        except Exception as cleanup_err:
            print(f"[worker] cleanup failed for {image_path}: {cleanup_err}")
