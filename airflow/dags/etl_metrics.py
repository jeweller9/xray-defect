"""Hourly ETL: aggregate prediction metrics into metrics_mart for Grafana."""
import os
from datetime import datetime, timedelta

import psycopg2

from airflow import DAG
from airflow.operators.python import PythonOperator

# Fail-fast: no default fallback (S6 audit).
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL environment variable is required for ETL. "
        "Set it in docker-compose.yml for airflow-webserver/scheduler."
    )

default_args = {
    'owner': 'mlops',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=1),
}

def run_etl():
    """Aggregates predictions into metrics_mart transactionally."""
    # ИСПРАВЛЕНИЕ S13: Убираем autocommit=True, используем транзакцию
    conn = psycopg2.connect(DATABASE_URL)
    cursor = conn.cursor()

    try:
        # Create metrics_mart table if not exists
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS metrics_mart (
                hour TIMESTAMP PRIMARY KEY,
                total_predictions INTEGER,
                avg_confidence FLOAT,
                avg_latency FLOAT,
                failed_count INTEGER,
                class_distribution JSONB
            );
        """)

        # ИСПРАВЛЕНИЕ S12, S13: Транзакция с UPSERT (ON CONFLICT)
        # Вместо скользящего окна с DELETE, мы пересчитываем закрытые часы.
        # Используем UPSERT, чтобы избежать дублей и дыр.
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
                -- NOTE: current (unclosed) hour included for demo; UPSERT prevents duplicates
            ) sub
            GROUP BY date_trunc('hour', created_at)
            ON CONFLICT (hour) DO UPDATE SET
                total_predictions = EXCLUDED.total_predictions,
                avg_confidence = EXCLUDED.avg_confidence,
                avg_latency = EXCLUDED.avg_latency,
                failed_count = EXCLUDED.failed_count,
                class_distribution = EXCLUDED.class_distribution;
        """)
        
        # Фиксируем транзакцию
        conn.commit()
        print("ETL completed successfully.")

    except Exception as e:
        # Откатываем при ошибке
        conn.rollback()
        print(f"ETL failed: {e}")
        raise e
    finally:
        cursor.close()
        conn.close()

with DAG(
    'xray_metrics_etl',
    default_args=default_args,
    description='ETL pipeline for X-Ray prediction metrics',
    schedule='@hourly',
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['xray', 'etl'],
) as dag:

    etl_task = PythonOperator(
        task_id='aggregate_metrics',
        python_callable=run_etl,
    )
