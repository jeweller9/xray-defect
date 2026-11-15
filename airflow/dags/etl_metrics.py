"""Hourly ETL: aggregate prediction metrics into metrics_mart for Grafana."""

import os
from datetime import datetime, timedelta

import psycopg2

from airflow import DAG
from airflow.operators.python import PythonOperator

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://xray:xray@postgres:5432/xray_db")

default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}


def run_etl():
    """Aggregates predictions into metrics_mart."""
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = True
    cursor = conn.cursor()

    # Create metrics_mart table if not exists
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS metrics_mart (
            id SERIAL PRIMARY KEY,
            hour TIMESTAMP NOT NULL,
            total_predictions INTEGER,
            avg_confidence FLOAT,
            avg_latency FLOAT,
            failed_count INTEGER,
            class_distribution JSONB
        );
    """)

    # Extract & Transform (aggregate last 24h to avoid duplicates on re-runs)
    # In a real system, we'd do incremental updates. For demo, we recalc last 24h.
    cursor.execute("""
        WITH stats AS (
            SELECT
                date_trunc('hour', created_at) AS hour,
                COUNT(*) AS total_predictions,
                AVG(confidence) AS avg_confidence,
                AVG(latency_ms) AS avg_latency,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_count
            FROM predictions
            WHERE created_at >= NOW() - INTERVAL '24 hours'
            GROUP BY 1
        )
        DELETE FROM metrics_mart WHERE hour >= NOW() - INTERVAL '24 hours';
    """)

    # Load (we do a simplified insert, in prod use COPY or upsert)
    cursor.execute("""
        INSERT INTO metrics_mart (hour, total_predictions, avg_confidence, avg_latency, failed_count, class_distribution)
        SELECT
            date_trunc('hour', created_at) AS hour,
            COUNT(*) AS total_predictions,
            AVG(confidence) AS avg_confidence,
            AVG(latency_ms) AS avg_latency,
            SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_count,
            jsonb_object_agg(COALESCE(class_name, 'unknown'), class_count) AS class_distribution
        FROM (
            SELECT created_at, status, confidence, latency_ms, class_name,
                   COUNT(*) OVER (PARTITION BY date_trunc('hour', created_at), class_name) AS class_count
            FROM predictions
            WHERE created_at >= NOW() - INTERVAL '24 hours'
        ) sub
        GROUP BY date_trunc('hour', created_at);
    """)

    cursor.close()
    conn.close()
    print("ETL completed successfully.")


with DAG(
    "xray_metrics_etl",
    default_args=default_args,
    description="ETL pipeline for X-Ray prediction metrics",
    schedule_interval="@hourly",  # Runs every hour
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["xray", "etl"],
) as dag:
    etl_task = PythonOperator(
        task_id="aggregate_metrics",
        python_callable=run_etl,
    )
