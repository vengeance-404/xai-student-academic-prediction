-- NeonDB (PostgreSQL) reference DDL for XAI Student Academic Prediction
-- Tables are also auto-created on startup when AUTO_CREATE_TABLES=true.

CREATE TABLE IF NOT EXISTS predictions (
    id UUID PRIMARY KEY,
    study_hours DOUBLE PRECISION NOT NULL,
    attendance DOUBLE PRECISION NOT NULL,
    sleep_hours DOUBLE PRECISION NOT NULL,
    internet_usage DOUBLE PRECISION NOT NULL,
    assignments_completed INTEGER NOT NULL,
    previous_score DOUBLE PRECISION NOT NULL,
    predicted_class INTEGER NOT NULL,
    prediction_label VARCHAR(32) NOT NULL,
    placement_probability DOUBLE PRECISION,
    model_name VARCHAR(128),
    model_version VARCHAR(64),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_predictions_prediction_label ON predictions (prediction_label);
CREATE INDEX IF NOT EXISTS ix_predictions_created_at ON predictions (created_at DESC);

CREATE TABLE IF NOT EXISTS shap_explanations (
    id UUID PRIMARY KEY,
    prediction_id UUID NOT NULL UNIQUE REFERENCES predictions(id) ON DELETE CASCADE,
    base_value DOUBLE PRECISION NOT NULL,
    prediction_label VARCHAR(32) NOT NULL,
    feature_contributions JSONB NOT NULL,
    waterfall_plot_path VARCHAR(255),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_shap_explanations_prediction_id ON shap_explanations (prediction_id);

CREATE TABLE IF NOT EXISTS training_jobs (
    id UUID PRIMARY KEY,
    status VARCHAR(32) NOT NULL,
    triggered_by VARCHAR(64) NOT NULL DEFAULT 'api',
    refresh_global_shap BOOLEAN NOT NULL DEFAULT TRUE,
    model_report JSONB,
    best_model_name VARCHAR(128),
    best_f1_score DOUBLE PRECISION,
    error_message TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_training_jobs_status ON training_jobs (status);
CREATE INDEX IF NOT EXISTS ix_training_jobs_created_at ON training_jobs (created_at DESC);
