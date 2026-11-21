-- S14: metrics_mart table created on init (not by Airflow DAG).
CREATE TABLE IF NOT EXISTS metrics_mart (
    hour TIMESTAMP PRIMARY KEY,
    total_predictions INTEGER,
    avg_confidence FLOAT,
    avg_latency FLOAT,
    failed_count INTEGER,
    class_distribution JSONB
);

-- S11: indexes for common queries
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_status ON predictions(status);
