"""Celery application configuration."""
import os

from celery import Celery

RABBITMQ_URL = os.getenv(
    "RABBITMQ_URL",
    "amqp://guest:guest@rabbitmq:5672//"
)

celery_app = Celery(
    "xray_defect",
    broker=RABBITMQ_URL,
    backend=None,  # no Celery result backend - we store results in PostgreSQL directly
    include=["api.tasks"],
)

celery_app.conf.update(
    task_ignore_result=True,      # worker stores results in DB, not in Celery backend
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,           # ack after task completes (safer for long tasks)
    worker_prefetch_multiplier=1,  # don't prefetch too many - inference is slow
)
