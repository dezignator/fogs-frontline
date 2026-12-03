-- =============================================================================
-- FOGS-FRONTLINE - Database Schema for Federated Auditing
-- Target: PostgreSQL 14+
-- =============================================================================

CREATE TABLE IF NOT EXISTS federated_rounds (
    round_id SERIAL PRIMARY KEY,
    start_time TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    end_time TIMESTAMP WITH TIME ZONE,
    global_accuracy FLOAT,
    global_loss FLOAT,
    rdp_epsilon FLOAT,
    participating_clients INTEGER,
    aggregated_model_hash VARCHAR(64) -- SHA-256 of the serialized model
);

CREATE TABLE IF NOT EXISTS client_metrics (
    metric_id SERIAL PRIMARY KEY,
    round_id INTEGER REFERENCES federated_rounds(round_id),
    client_id INTEGER,
    local_loss FLOAT,
    local_accuracy FLOAT,
    sample_count INTEGER,
    dp_noise_scale FLOAT,
    execution_time_ms INTEGER,
    wan_latency_ms INTEGER,
    status VARCHAR(20) -- 'SUCCESS', 'FAILED', 'DROPPED'
);

CREATE TABLE IF NOT EXISTS attack_detections (
    detection_id SERIAL PRIMARY KEY,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    client_id INTEGER,
    source_ip VARCHAR(45),
    destination_ip VARCHAR(45),
    attack_category VARCHAR(50),
    confidence_score FLOAT,
    action_taken VARCHAR(50) -- 'BLOCKED', 'ALERTED', 'IGNORED'
);

-- Index for fast querying
CREATE INDEX idx_client_metrics_round ON client_metrics(round_id);
CREATE INDEX idx_attack_timestamp ON attack_detections(timestamp);

-- Insert a mock audit record
INSERT INTO federated_rounds (global_accuracy, global_loss, rdp_epsilon, participating_clients)
VALUES (0.9998, 0.0041, 1.0, 20);
