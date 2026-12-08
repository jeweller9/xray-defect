"""Database layer for the X-Ray Defect API."""
import uuid
from datetime import datetime

# Fail-fast FIRST: check env before any heavy imports (S6 audit)
from src.env import require_env

DATABASE_URL = require_env(
    "DATABASE_URL",
    purpose="(e.g. postgresql://user:pass@host:5432/db)",
)

from sqlalchemy import JSON, Column, DateTime, Float, Integer, String, create_engine, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import declarative_base, sessionmaker

engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5, max_overflow=10)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


class Prediction(Base):
    __tablename__ = "predictions"
    task_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    status = Column(String(20), nullable=False, default="pending")
    filename = Column(String(255))
    class_name = Column(String(50))
    class_id = Column(Integer)
    confidence = Column(Float)
    probabilities = Column(JSON)
    latency_ms = Column(Float)
    error = Column(String)
    model_version = Column(String(64), default="efficientnet_b0_grouped_v1")
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime)


def init_db():
    """Create tables and run idempotent migrations (A4, S11)."""
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(
            "ALTER TABLE predictions "
            "ADD COLUMN IF NOT EXISTS model_version VARCHAR(64) "
            "DEFAULT 'efficientnet_b0_grouped_v1'"
        ))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_predictions_created_at "
            "ON predictions(created_at DESC)"
        ))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_predictions_status "
            "ON predictions(status)"
        ))


def get_session():
    return SessionLocal()
