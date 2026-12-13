"""Flask Blueprint defining all REST API endpoints."""

from __future__ import annotations

from typing import Any

from flask import Blueprint, jsonify, request, send_file
from sqlalchemy import desc, func, select
from sqlalchemy.orm import joinedload

from backend.db import db_manager
from backend.models import PredictionRecord
from backend.schemas import (
    ValidationError,
    parse_pagination,
    parse_uuid,
    validate_student_features,
)
from backend.services import (
    ArtifactNotReadyError,
    ConflictError,
    artifact_manager,
    explanation_service,
    global_explanation_service,
    prediction_service,
    training_service,
)
from src.exception import CustomException
from src.logger import logging

api_bp = Blueprint("api", __name__)


def _json_payload() -> dict[str, Any]:
    """Parse JSON body and raise ValidationError when missing or malformed."""
    data = request.get_json(silent=True)
    if data is None or not isinstance(data, dict):
        raise ValidationError("Request body must be valid JSON object")
    return data


def _parse_bool(value: Any, field_name: str, default: bool = False) -> bool:
    """Strictly parse a boolean value from JSON payloads."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    raise ValidationError(
        f"Invalid boolean for '{field_name}'",
        errors={field_name: "Must be true or false"},
    )


@api_bp.get("/")
def index():
    """Return API service metadata and available endpoints."""
    return (
        jsonify(
            {
                "service": "XAI Student Academic Prediction API",
                "status": "running",
                "endpoints": {
                    "health": "GET /health",
                    "predict": "POST /predict",
                    "explain": "POST /explain",
                    "global_explanations": "GET /explanations/global",
                    "global_plot": "GET /explanations/global/plots/<filename>",
                    "predictions": "GET /predictions",
                    "prediction_detail": "GET /predictions/<id>",
                    "train": "POST /train",
                    "train_status": "GET /train/status/<job_id>",
                },
            }
        ),
        200,
    )


@api_bp.get("/health")
def health_check():
    """Verify API status, model/preprocessor artifacts, and NeonDB connectivity."""
    db_status = db_manager.check_health()
    artifacts_status = artifact_manager.health_status()

    healthy = bool(db_status.get("connected")) and bool(artifacts_status.get("ready"))
    status_code = 200 if healthy else 503

    return (
        jsonify(
            {
                "status": "ok" if healthy else "degraded",
                "database": db_status,
                "artifacts": artifacts_status,
            }
        ),
        status_code,
    )


@api_bp.post("/predict")
def predict():
    """Validate student features, run prediction pipeline, and persist in NeonDB."""
    payload = _json_payload()
    features = validate_student_features(payload)

    session = db_manager.get_session()
    record = prediction_service.predict_and_store(session, features)
    return jsonify(record.to_dict(include_explanation=False)), 201


@api_bp.post("/explain")
def explain():
    """Generate local SHAP explanation, persist in NeonDB, and return contributions."""
    payload = _json_payload()
    generate_plot = _parse_bool(
        payload.get("generate_plot"), field_name="generate_plot", default=False
    )

    raw_prediction_id = payload.get("prediction_id")
    prediction_uuid = (
        parse_uuid(raw_prediction_id, field_name="prediction_id")
        if raw_prediction_id is not None
        else None
    )

    # Allow explaining either an existing prediction_id alone or explicit features.
    has_feature_keys = any(
        k in payload
        for k in (
            "study_hours",
            "attendance",
            "sleep_hours",
            "internet_usage",
            "assignments_completed",
            "previous_score",
        )
    )

    if prediction_uuid is not None and has_feature_keys:
        raise ValidationError(
            "Provide either 'prediction_id' or student feature fields, not both",
            errors={
                "prediction_id": "Cannot combine prediction_id with overriding feature fields"
            },
        )

    if prediction_uuid is None:
        features = validate_student_features(payload)
    else:
        features = None

    session = db_manager.get_session()
    try:
        prediction_record, explanation_record = explanation_service.explain_and_store(
            session=session,
            features=features,
            prediction_id=prediction_uuid,
            generate_plot=generate_plot,
        )
    except LookupError as exc:
        return jsonify({"error": "Not Found", "message": str(exc)}), 404

    response = explanation_record.to_dict()
    response["features"] = prediction_record.features_dict()
    response["predicted_class"] = prediction_record.predicted_class
    response["placement_probability"] = prediction_record.placement_probability
    if explanation_record.waterfall_plot_path:
        response["waterfall_plot_url"] = (
            f"/explanations/global/plots/{explanation_record.waterfall_plot_path}"
        )

    return jsonify(response), 201


@api_bp.get("/explanations/global")
def get_global_explanations():
    """Return global SHAP feature importance and generated SHAP plot links."""
    plot_name = request.args.get("plot")
    if plot_name:
        try:
            plot_path = global_explanation_service.resolve_plot_path(plot_name)
        except ValueError as exc:
            return jsonify({"error": "Bad Request", "message": str(exc)}), 400
        except FileNotFoundError as exc:
            return jsonify({"error": "Not Found", "message": str(exc)}), 404
        return send_file(plot_path, mimetype="image/png")

    refresh = request.args.get("refresh", "false").lower() == "true"
    data = global_explanation_service.get_global_explanations(refresh=refresh)
    return jsonify(data), 200


@api_bp.get("/explanations/global/plots/<path:filename>")
def get_global_shap_plot(filename: str):
    """Serve a generated SHAP PNG plot from artifacts/."""
    try:
        plot_path = global_explanation_service.resolve_plot_path(filename)
    except ValueError as exc:
        return jsonify({"error": "Bad Request", "message": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": "Not Found", "message": str(exc)}), 404

    return send_file(plot_path, mimetype="image/png")


@api_bp.get("/predictions")
def list_predictions():
    """Retrieve paginated prediction history from NeonDB."""
    limit, offset = parse_pagination(
        request.args.get("limit"),
        request.args.get("offset"),
    )
    prediction_filter = request.args.get("prediction")
    include_explanation = (
        request.args.get("include_explanation", "false").lower() == "true"
    )

    session = db_manager.get_session()
    base_query = select(PredictionRecord)

    if prediction_filter:
        normalized = prediction_filter.strip()
        if normalized not in {"Placed", "Not Placed"}:
            raise ValidationError(
                "Invalid prediction filter",
                errors={"prediction": "Must be 'Placed' or 'Not Placed'"},
            )
        base_query = base_query.where(
            PredictionRecord.prediction_label == normalized
        )

    count_query = select(func.count()).select_from(base_query.subquery())
    total = int(session.execute(count_query).scalar_one())

    items_query = (
        base_query.options(joinedload(PredictionRecord.explanation))
        .order_by(desc(PredictionRecord.created_at))
        .limit(limit)
        .offset(offset)
    )
    records = session.execute(items_query).scalars().all()

    return (
        jsonify(
            {
                "items": [
                    record.to_dict(include_explanation=include_explanation)
                    for record in records
                ],
                "total": total,
                "limit": limit,
                "offset": offset,
            }
        ),
        200,
    )


@api_bp.get("/predictions/<prediction_id>")
def get_prediction(prediction_id: str):
    """Retrieve a single prediction record and its local SHAP explanation."""
    pred_uuid = parse_uuid(prediction_id, field_name="prediction_id")

    session = db_manager.get_session()
    stmt = (
        select(PredictionRecord)
        .options(joinedload(PredictionRecord.explanation))
        .where(PredictionRecord.id == pred_uuid)
    )
    record = session.execute(stmt).scalar_one_or_none()
    if record is None:
        return (
            jsonify(
                {
                    "error": "Not Found",
                    "message": f"Prediction '{prediction_id}' not found",
                }
            ),
            404,
        )

    return jsonify(record.to_dict(include_explanation=True)), 200


@api_bp.post("/train")
def trigger_training():
    """Trigger TrainPipeline asynchronously and track job status in NeonDB."""
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object")

    refresh_global_shap = _parse_bool(
        body.get("refresh_global_shap"),
        field_name="refresh_global_shap",
        default=True,
    )
    triggered_by = str(body.get("triggered_by", "api"))

    session = db_manager.get_session()
    job = training_service.trigger_training(
        session=session,
        triggered_by=triggered_by,
        refresh_global_shap=refresh_global_shap,
    )

    payload = job.to_dict()
    payload["status_url"] = f"/train/status/{job.id}"
    return jsonify(payload), 202


@api_bp.get("/train/status/<job_id>")
def get_training_status(job_id: str):
    """Fetch background training job status and metrics from NeonDB."""
    job_uuid = parse_uuid(job_id, field_name="job_id")
    session = db_manager.get_session()
    job = training_service.get_job(session, job_uuid)

    if job is None:
        return (
            jsonify(
                {
                    "error": "Not Found",
                    "message": f"Training job '{job_id}' not found",
                }
            ),
            404,
        )

    return jsonify(job.to_dict()), 200


@api_bp.app_errorhandler(ValidationError)
def handle_validation_error(exc: ValidationError):
    """Return 422 Unprocessable Entity for input validation errors."""
    return (
        jsonify(
            {
                "error": "Validation Error",
                "message": exc.message,
                "details": exc.errors,
            }
        ),
        422,
    )


@api_bp.app_errorhandler(ConflictError)
def handle_conflict_error(exc: ConflictError):
    """Return 409 Conflict when an active training job prevents another run."""
    return (
        jsonify(
            {
                "error": "Conflict",
                "message": exc.message,
                "details": exc.details,
            }
        ),
        409,
    )


@api_bp.app_errorhandler(ArtifactNotReadyError)
def handle_artifact_error(exc: ArtifactNotReadyError):
    """Return 503 Service Unavailable when required model/SHAP artifacts are missing."""
    return (
        jsonify(
            {
                "error": "Artifacts Unavailable",
                "message": str(exc),
            }
        ),
        503,
    )


@api_bp.app_errorhandler(CustomException)
def handle_custom_exception(exc: CustomException):
    """Return 500 Internal Server Error for wrapped src/ pipeline exceptions."""
    logging.error(f"Pipeline CustomException: {exc}")
    return (
        jsonify(
            {
                "error": "Pipeline Error",
                "message": str(exc),
            }
        ),
        500,
    )


@api_bp.app_errorhandler(404)
def handle_not_found(_exc):
    """Return JSON 404 for unknown routes."""
    return jsonify({"error": "Not Found", "message": "Endpoint not found"}), 404


@api_bp.app_errorhandler(405)
def handle_method_not_allowed(_exc):
    """Return JSON 405 for unsupported HTTP methods."""
    return (
        jsonify({"error": "Method Not Allowed", "message": "Method not allowed"}),
        405,
    )


@api_bp.app_errorhandler(Exception)
def handle_unexpected_error(exc: Exception):
    """Catch-all JSON error handler for unhandled exceptions."""
    logging.exception("Unhandled error in Flask API")
    return (
        jsonify(
            {
                "error": "Internal Server Error",
                "message": str(exc),
            }
        ),
        500,
    )
