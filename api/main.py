"""FastAPI service - async inference via Celery + Redis + PostgreSQL."""

import io
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image
from prometheus_fastapi_instrumentator import Instrumentator

from api.db import Prediction, get_session, init_db
from api.tasks import predict_image_task

# S2: защита от decompression bomb
Image.MAX_IMAGE_PIXELS = 100_000_000

# Shared volume with the worker (mounted via docker-compose)
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/app/uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
API_KEY = os.getenv("API_KEY", "")


async def verify_api_key(x_api_key: str = Header(None, alias="X-API-Key")):
    """Validate X-API-Key header. If API_KEY is not set, auth is disabled (dev mode)."""
    if not API_KEY:
        return  # dev mode: no auth
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Initializing database...")
    init_db()
    print(f"Upload directory: {UPLOAD_DIR}")
    print("Database ready.")
    yield


app = FastAPI(
    title="X-Ray Defect Detection API",
    description=(
        "Async MLOps service for X-ray defect classification.\n\n"
        "**Flow:**\n"
        "1. `POST /predict` — submit image, get `task_id` (202)\n"
        "2. `GET /predict/{task_id}` — poll for status/result\n"
    ),
    version="2.1.0",
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "xray-defect-api",
        "version": "2.1.0",
    }


@app.post("/predict", status_code=202, dependencies=[Depends(verify_api_key)])
async def submit_prediction(file: UploadFile = File(...)) -> dict:
    """Submit image for async inference. Saves file to disk, enqueues path only."""
    # Validate image
    try:
        chunks = []
        total = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large (max {MAX_FILE_SIZE // 1024 // 1024} MB)",
                )
            chunks.append(chunk)
        image_data = b"".join(chunks)
        Image.open(io.BytesIO(image_data)).verify()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}") from None

    task_id = str(uuid.uuid4())

    # Save image to shared volume (worker reads from the same path)
    file_path = UPLOAD_DIR / f"{task_id}.png"
    file_path.write_bytes(image_data)

    # Create DB record
    session = get_session()
    try:
        pred = Prediction(
            task_id=task_id,
            status="pending",
            filename=file.filename or "unknown",
        )
        session.add(pred)
        session.commit()
    except Exception as e:
        session.rollback()
        session.close()
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"DB error: {e}") from e
    finally:
        session.close()

    # S3: atomic enqueue — if Redis fails, mark record failed and clean file
    try:
        predict_image_task.delay(
            task_id=task_id,
            image_path=str(file_path),
            filename=file.filename or "unknown",
        )
    except Exception as e:
        # Rollback: mark failed + remove file
        session = get_session()
        try:
            pred = session.get(Prediction, task_id)
            if pred is not None:
                pred.status = "failed"
                pred.error = f"Enqueue failed: {e}"
                session.commit()
        finally:
            session.close()
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=f"Queue unavailable: {e}") from e

    return {
        "task_id": task_id,
        "status": "pending",
        "poll_url": f"/predict/{task_id}",
    }


@app.get("/predict/{task_id}")
async def get_prediction(task_id: UUID) -> dict:
    """Poll prediction status/result."""
    session = get_session()
    try:
        pred = session.get(Prediction, task_id)
        if pred is None:
            raise HTTPException(status_code=404, detail="Task not found")

        response = {
            "task_id": str(pred.task_id),
            "status": pred.status,
            "filename": pred.filename,
            "created_at": pred.created_at.isoformat() if pred.created_at else None,
            "completed_at": pred.completed_at.isoformat() if pred.completed_at else None,
        }
        if pred.status == "completed":
            response.update(
                {
                    "class_name": pred.class_name,
                    "class_id": pred.class_id,
                    "confidence": pred.confidence,
                    "probabilities": pred.probabilities,
                    "latency_ms": pred.latency_ms,
                "model_version": pred.model_version,
                }
            )
        elif pred.status == "failed":
            response["error"] = pred.error
        return response
    finally:
        session.close()

@app.get("/predictions")
async def list_predictions(
    limit: int = 100,
    offset: int = 0,
    _=Depends(verify_api_key),
) -> dict:
    """A1: paginated list of recent predictions (for UI)."""
    if limit < 1 or limit > 500:
        raise HTTPException(status_code=400, detail="limit must be in [1, 500]")
    if offset < 0:
        raise HTTPException(status_code=400, detail="offset must be >= 0")

    session = get_session()
    try:
        total = session.query(Prediction).count()
        rows = (
            session.query(Prediction)
            .order_by(Prediction.created_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        items = [
            {
                "task_id": str(r.task_id),
                "status": r.status,
                "filename": r.filename,
                "class_name": r.class_name,
                "confidence": r.confidence,
                "latency_ms": r.latency_ms,
                "model_version": r.model_version,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "completed_at": r.completed_at.isoformat() if r.completed_at else None,
            }
            for r in rows
        ]
        return {"total": total, "limit": limit, "offset": offset, "items": items}
    finally:
        session.close()


@app.get("/stats")
async def get_stats(_=Depends(verify_api_key)) -> dict:
    """A1: aggregate stats for analytics dashboard."""
    from sqlalchemy import func
    session = get_session()
    try:
        total = session.query(Prediction).count()
        completed = session.query(Prediction).filter(Prediction.status == "completed").count()
        failed = session.query(Prediction).filter(Prediction.status == "failed").count()

        class_counts = (
            session.query(Prediction.class_name, func.count(Prediction.task_id))
            .filter(Prediction.status == "completed")
            .group_by(Prediction.class_name)
            .all()
        )
        class_distribution = {cls: cnt for cls, cnt in class_counts if cls}

        avg_latency = (
            session.query(func.avg(Prediction.latency_ms))
            .filter(Prediction.status == "completed")
            .scalar()
        )

        return {
            "total": total,
            "completed": completed,
            "failed": failed,
            "class_distribution": class_distribution,
            "avg_latency_ms": float(avg_latency) if avg_latency else None,
        }
    finally:
        session.close()

