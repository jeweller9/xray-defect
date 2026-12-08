"""A14: Daily cleanup of old predictions to prevent unbounded DB growth."""
import os
from datetime import datetime, timedelta

import psycopg2

from airflow import DAG
from airflow.operators.python import PythonOperator

# Fail-fast: no default fallback (S6 audit).
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL environment variable is required for cleanup DAG. "
        "Set it in docker-compose.yml for airflow-webserver/scheduler."
    )
RETENTION_DAYS = int(os.getenv("PREDICTIONS_RETENTION_DAYS", "30"))

default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def cleanup_old_predictions():
    """Delete predictions older than RETENTION_DAYS days."""
    conn = psycopg2.connect(DATABASE_URL)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM predictions WHERE created_at < NOW() - INTERVAL '%s days'",
            (RETENTION_DAYS,),
        )
        deleted = cursor.rowcount
        conn.commit()
        print(f"[cleanup] Deleted {deleted} predictions older than {RETENTION_DAYS} days")
    except Exception as e:
        conn.rollback()
        print(f"[cleanup] Failed: {e}")
        raise
    finally:
        cursor.close()
        conn.close()


with DAG(
    "xray_cleanup_predictions",
    default_args=default_args,
    description="A14: Daily cleanup of old predictions",
    schedule="0 3 * * *",  # 03:00 UTC daily
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["xray", "maintenance"],
) as dag:

    cleanup_task = PythonOperator(
        task_id="cleanup_old_predictions",
        python_callable=cleanup_old_predictions,
    )
