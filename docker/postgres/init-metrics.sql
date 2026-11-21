-- S14: metrics_mart table created on init (not by Airflow DAG).
-- NOTE: do NOT touch `predictions` table here — it's created by api/db.py on startup.
-- All predictions-related migrations (indexes, columns) live in api/db.py::init_db().

CREATE TABLE IF NOT EXISTS metrics_mart (
    hour TIMESTAMP PRIMARY KEY,
    total_predictions INTEGER,
    avg_confidence FLOAT,
    avg_latency FLOAT,
    failed_count INTEGER,
    class_distribution JSONB
);
