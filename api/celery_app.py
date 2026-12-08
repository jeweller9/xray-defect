"""Celery application configuration using Redis as broker."""
from celery import Celery
from celery.signals import worker_ready
from prometheus_client import start_http_server

from src.env import require_env

# Fail-fast: no default fallback (S6 audit).
REDIS_URL = require_env(
    "REDIS_URL",
    purpose="(e.g. redis://:password@host:6379/0)",
)

celery_app = Celery(
    "xray_defect",
    broker=REDIS_URL,
    backend=None,
    include=["api.tasks"],
)

celery_app.conf.update(
    task_ignore_result=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)


@worker_ready.connect
def _start_metrics_server(**kwargs):
    """S7: start Prometheus server on worker startup (not on import)."""
    print("[worker] Starting Prometheus metrics server on :9091")
    start_http_server(9091)
