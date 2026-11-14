"""Database layer for the X-Ray Defect API."""
import os
import uuid
from datetime import datetime

from sqlalchemy import (
    create_engine, Column, String, Float, Integer, DateTime, JSON
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://xray:xray@postgres:5432/xray_db"
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5, max_overflow=10)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


class Prediction(Base):
    __tablename__ = "predictions"
    task_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    status = Column(String(20), nullable=False, default="pending")  # pending/processing/completed/failed
    filename = Column(String(255))
    class_name = Column(String(50))
    class_id = Column(Integer)
    confidence = Column(Float)
    probabilities = Column(JSON)
    latency_ms = Column(Float)
    error = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime)


def init_db():
    """Create tables. Called once at startup."""
    Base.metadata.create_all(engine)


def get_session():
    return SessionLocal()
