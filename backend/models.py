"""SQLAlchemy ORM models for predictions, local SHAP explanations, and training jobs."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db import Base

JSONVariant = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class PredictionRecord(Base):
    """Persisted student placement prediction record."""

    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    study_hours: Mapped[float] = mapped_column(Float, nullable=False)
    attendance: Mapped[float] = mapped_column(Float, nullable=False)
    sleep_hours: Mapped[float] = mapped_column(Float, nullable=False)
    internet_usage: Mapped[float] = mapped_column(Float, nullable=False)
    assignments_completed: Mapped[int] = mapped_column(Integer, nullable=False)
    previous_score: Mapped[float] = mapped_column(Float, nullable=False)

    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False)
    prediction_label: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    placement_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False, index=True
    )

    explanation: Mapped[ShapExplanationRecord | None] = relationship(
        "ShapExplanationRecord",
        back_populates="prediction",
        uselist=False,
        cascade="all, delete-orphan",
    )

    def features_dict(self) -> dict[str, Any]:
        """Return input features formatted for API responses and pipelines."""
        return {
            "study_hours": self.study_hours,
            "attendance": self.attendance,
            "sleep_hours": self.sleep_hours,
            "internet_usage": self.internet_usage,
            "assignments_completed": self.assignments_completed,
            "previous_score": self.previous_score,
        }

    def to_dict(self, include_explanation: bool = False) -> dict[str, Any]:
        """Serialize prediction record to a JSON-safe dictionary."""
        payload: dict[str, Any] = {
            "id": str(self.id),
            "features": self.features_dict(),
            "predicted_class": self.predicted_class,
            "prediction": self.prediction_label,
            "placement_probability": self.placement_probability,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "has_explanation": self.explanation is not None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        if include_explanation:
            payload["explanation"] = (
                self.explanation.to_dict() if self.explanation is not None else None
            )
        return payload


class ShapExplanationRecord(Base):
    """Persisted local SHAP explanation linked to a prediction."""

    __tablename__ = "shap_explanations"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    prediction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("predictions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    base_value: Mapped[float] = mapped_column(Float, nullable=False)
    prediction_label: Mapped[str] = mapped_column(String(32), nullable=False)
    feature_contributions: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONVariant, nullable=False
    )
    waterfall_plot_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    prediction: Mapped[PredictionRecord] = relationship(
        "PredictionRecord", back_populates="explanation"
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize local SHAP explanation record to a JSON-safe dictionary."""
        return {
            "id": str(self.id),
            "prediction_id": str(self.prediction_id),
            "prediction": self.prediction_label,
            "base_value": self.base_value,
            "feature_contributions": self.feature_contributions,
            "waterfall_plot_path": self.waterfall_plot_path,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class TrainingJob(Base):
    """Persisted background training pipeline run metadata and status."""

    __tablename__ = "training_jobs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="queued", index=True
    )
    triggered_by: Mapped[str] = mapped_column(
        String(64), nullable=False, default="api"
    )
    refresh_global_shap: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    model_report: Mapped[dict[str, Any] | None] = mapped_column(
        JSONVariant, nullable=True
    )
    best_model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    best_f1_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False, index=True
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize training job metadata to a JSON-safe dictionary."""
        return {
            "job_id": str(self.id),
            "status": self.status,
            "triggered_by": self.triggered_by,
            "refresh_global_shap": self.refresh_global_shap,
            "best_model_name": self.best_model_name,
            "best_f1_score": self.best_f1_score,
            "model_report": self.model_report,
            "error_message": self.error_message,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
