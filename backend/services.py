"""Service layer integrating Flask API routes with src/ ML & SHAP pipelines."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

if "MPLCONFIGDIR" not in os.environ:
    _mpl_dir = Path(tempfile.gettempdir()) / "xai_student_mplconfig"
    _mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl_dir)

import matplotlib

# Force non-interactive backend before importing pyplot or shap visualizations.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sqlalchemy import desc, select
from werkzeug.utils import secure_filename

from backend.config import Config, FEATURE_NAMES
from backend.db import db_manager
from backend.models import PredictionRecord, ShapExplanationRecord, TrainingJob, utcnow
from src.components.model_explainer import ModelExplainer
from src.exception import CustomException
from src.logger import logging
from src.pipeline.global_shap import GlobalShapExplainer
from src.pipeline.predict_pipeline import CustomData, PredictPipeline
from src.pipeline.train_pipeline import TrainPipeline
from src.utils import load_object


class ConflictError(Exception):
    """Raised when an operation conflicts with an active resource state."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ArtifactNotReadyError(Exception):
    """Raised when required model/preprocessor/SHAP artifacts are missing."""


_PLOT_LOCK = threading.Lock()
_CWD_LOCK = threading.Lock()


def _to_json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays into JSON-serializable Python types."""
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _file_version_tag(path: Path) -> str | None:
    """Return a short deterministic fingerprint for an artifact file."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


@contextmanager
def _project_cwd(base_dir: Path) -> Generator[None, None, None]:
    """Ensure relative paths inside src/ resolve against project root."""
    with _CWD_LOCK:
        previous_cwd = Path.cwd()
        if previous_cwd != base_dir:
            os.chdir(str(base_dir))
        try:
            yield
        finally:
            if Path.cwd() != previous_cwd:
                os.chdir(str(previous_cwd))


class ArtifactManager:
    """Thread-safe cache and reloader for model.pkl and preprocessor.pkl."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model_path: Path = Config.MODEL_PATH
        self._preprocessor_path: Path = Config.PREPROCESSOR_PATH
        self._artifacts_dir: Path = Config.ARTIFACTS_DIR
        self._base_dir: Path = Config.BASE_DIR

        self._model: Any = None
        self._preprocessor: Any = None
        self._model_name: str | None = None
        self._model_version: str | None = None
        self._loaded_at: datetime | None = None

    def configure(
        self,
        base_dir: Path,
        artifacts_dir: Path,
        model_path: Path,
        preprocessor_path: Path,
    ) -> None:
        """Update artifact paths from application configuration."""
        with self._lock:
            self._base_dir = base_dir
            self._artifacts_dir = artifacts_dir
            self._model_path = model_path
            self._preprocessor_path = preprocessor_path

    @contextmanager
    def read_lock(self) -> Generator[None, None, None]:
        """Acquire shared/re-entrant lock while pipelines read disk artifacts."""
        with self._lock:
            yield

    def reload(self) -> dict[str, Any]:
        """Load or reload model and preprocessor from disk atomically."""
        with self._lock:
            if not self._model_path.is_file():
                raise ArtifactNotReadyError(
                    f"Model artifact not found at {self._model_path}"
                )
            if not self._preprocessor_path.is_file():
                raise ArtifactNotReadyError(
                    f"Preprocessor artifact not found at {self._preprocessor_path}"
                )

            try:
                model = load_object(str(self._model_path))
                preprocessor = load_object(str(self._preprocessor_path))
            except CustomException:
                raise
            except Exception as exc:
                raise CustomException(exc, sys) from exc

            self._model = model
            self._preprocessor = preprocessor
            self._model_name = type(model).__name__
            self._model_version = _file_version_tag(self._model_path)
            self._loaded_at = utcnow()

            logging.info(
                f"Cached artifacts reloaded: model={self._model_name}, version={self._model_version}"
            )
            return self.metadata()

    def ensure_loaded(self) -> None:
        """Load artifacts if they are not currently cached."""
        with self._lock:
            if self._model is None or self._preprocessor is None:
                self.reload()

    def get_artifacts(self) -> tuple[Any, Any, str | None, str | None]:
        """Return cached (model, preprocessor, model_name, model_version)."""
        with self._lock:
            self.ensure_loaded()
            return (
                self._model,
                self._preprocessor,
                self._model_name,
                self._model_version,
            )

    def metadata(self) -> dict[str, Any]:
        """Return current cached model metadata."""
        with self._lock:
            return {
                "model_loaded": self._model is not None,
                "preprocessor_loaded": self._preprocessor is not None,
                "model_name": self._model_name,
                "model_version": self._model_version,
                "loaded_at": self._loaded_at.isoformat() if self._loaded_at else None,
            }

    def health_status(self) -> dict[str, Any]:
        """Inspect artifact files and verify cached objects are ready."""
        with self._lock:
            model_exists = self._model_path.is_file()
            preprocessor_exists = self._preprocessor_path.is_file()
            global_shap_exists = (
                self._artifacts_dir / "global_shap_importance.csv"
            ).is_file()

            load_error: str | None = None
            if model_exists and preprocessor_exists and (
                self._model is None or self._preprocessor is None
            ):
                try:
                    self.reload()
                except Exception as exc:
                    load_error = str(exc)

            status = self.metadata()
            status.update(
                {
                    "artifacts_dir": str(self._artifacts_dir),
                    "model_file_exists": model_exists,
                    "preprocessor_file_exists": preprocessor_exists,
                    "global_shap_csv_exists": global_shap_exists,
                    "ready": bool(
                        model_exists
                        and preprocessor_exists
                        and status["model_loaded"]
                        and status["preprocessor_loaded"]
                        and load_error is None
                    ),
                }
            )
            if load_error:
                status["error"] = load_error
            return status


artifact_manager = ArtifactManager()


class CachedPredictPipeline(PredictPipeline):
    """Extends src.pipeline.predict_pipeline.PredictPipeline with safe artifact caching."""

    def predict_with_metadata(self, features: pd.DataFrame) -> dict[str, Any]:
        """Run inference using PredictPipeline feature ordering and cached artifacts."""
        try:
            model, preprocessor, model_name, model_version = (
                artifact_manager.get_artifacts()
            )
            ordered = features[FEATURE_NAMES]
            data_scaled = preprocessor.transform(ordered)

            raw_pred = model.predict(data_scaled)
            predicted_class = int(raw_pred[0])
            prediction_label = "Placed" if predicted_class == 1 else "Not Placed"

            placement_probability: float | None = None
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(data_scaled)
                classes = list(getattr(model, "classes_", [0, 1]))
                if 1 in classes:
                    pos_idx = classes.index(1)
                    placement_probability = round(float(probs[0][pos_idx]), 6)

            return {
                "predicted_class": predicted_class,
                "prediction_label": prediction_label,
                "placement_probability": placement_probability,
                "model_name": model_name,
                "model_version": model_version,
            }
        except ArtifactNotReadyError:
            raise
        except CustomException:
            raise
        except Exception as exc:
            logging.exception("Error occurred during cached prediction")
            raise CustomException(exc, sys) from exc


class PredictionService:
    """Runs inference and persists PredictionRecord entries in NeonDB."""

    def __init__(self) -> None:
        self._pipeline = CachedPredictPipeline()

    def build_dataframe(self, features: dict[str, Any]) -> pd.DataFrame:
        """Build a 1-row DataFrame using src.pipeline.predict_pipeline.CustomData."""
        custom_data = CustomData(
            study_hours=float(features["study_hours"]),
            attendance=float(features["attendance"]),
            sleep_hours=float(features["sleep_hours"]),
            internet_usage=float(features["internet_usage"]),
            assignments_completed=int(features["assignments_completed"]),
            previous_score=float(features["previous_score"]),
        )
        return custom_data.get_data_as_dataframe()

    def predict_and_store(
        self, session: Any, features: dict[str, Any]
    ) -> PredictionRecord:
        """Predict placement outcome and persist record to NeonDB."""
        student_df = self.build_dataframe(features)
        result = self._pipeline.predict_with_metadata(student_df)

        record = PredictionRecord(
            study_hours=float(features["study_hours"]),
            attendance=float(features["attendance"]),
            sleep_hours=float(features["sleep_hours"]),
            internet_usage=float(features["internet_usage"]),
            assignments_completed=int(features["assignments_completed"]),
            previous_score=float(features["previous_score"]),
            predicted_class=result["predicted_class"],
            prediction_label=result["prediction_label"],
            placement_probability=result["placement_probability"],
            model_name=result["model_name"],
            model_version=result["model_version"],
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return record


class ExplanationService:
    """Generates local SHAP explanations via ModelExplainer and stores them in NeonDB."""

    def __init__(
        self,
        artifacts_dir: Path | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self._artifacts_dir = artifacts_dir or Config.ARTIFACTS_DIR
        self._base_dir = base_dir or Config.BASE_DIR
        self._prediction_service = PredictionService()

    def configure(self, artifacts_dir: Path, base_dir: Path) -> None:
        """Update service paths from application configuration."""
        self._artifacts_dir = artifacts_dir
        self._base_dir = base_dir

    def _explain_with_fallback(
        self, student_df: pd.DataFrame
    ) -> dict[str, Any]:
        """Call src.components.model_explainer.ModelExplainer with linear fallback."""
        with artifact_manager.read_lock():
            with _project_cwd(self._base_dir):
                try:
                    explainer = ModelExplainer()
                    return explainer.explain_prediction(student_df)
                except CustomException as exc:
                    # ModelExplainer uses shap.TreeExplainer; if a linear model
                    # (e.g., LogisticRegression) was selected during retrain,
                    # fall back to shap.LinearExplainer cleanly.
                    model, preprocessor, _, _ = artifact_manager.get_artifacts()
                    if not hasattr(model, "coef_"):
                        raise exc

                    logging.info(
                        "Falling back to shap.LinearExplainer for non-tree model"
                    )
                    scaled_data = preprocessor.transform(student_df[FEATURE_NAMES])
                    scaled_df = pd.DataFrame(scaled_data, columns=FEATURE_NAMES)

                    train_csv = self._artifacts_dir / "train.csv"
                    if train_csv.is_file():
                        bg_raw = pd.read_csv(train_csv)[FEATURE_NAMES].head(200)
                        bg_scaled = preprocessor.transform(bg_raw)
                    else:
                        bg_scaled = scaled_data

                    linear_exp = shap.LinearExplainer(model, bg_scaled)
                    shap_values = linear_exp.shap_values(scaled_df)
                    values = np.asarray(shap_values)[0]
                    base_val = float(np.asarray(linear_exp.expected_value).reshape(-1)[0])

                    explanation_df = pd.DataFrame(
                        {"Feature": FEATURE_NAMES, "SHAP Value": values}
                    )
                    explanation_df["Impact"] = np.where(
                        explanation_df["SHAP Value"] > 0,
                        "Supports Placed",
                        "Supports Not Placed",
                    )
                    explanation_df["Absolute Impact"] = explanation_df["SHAP Value"].abs()
                    explanation_df = explanation_df.sort_values(
                        by="Absolute Impact", ascending=False
                    ).reset_index(drop=True)

                    pred_cls = int(model.predict(scaled_data)[0])
                    pred_label = "Placed" if pred_cls == 1 else "Not Placed"
                    shap_explanation = shap.Explanation(
                        values=values,
                        base_values=base_val,
                        data=scaled_df.iloc[0].values,
                        feature_names=FEATURE_NAMES,
                    )
                    return {
                        "prediction": pred_label,
                        "base_value": base_val,
                        "feature_importance": explanation_df,
                        "shap_explanation": shap_explanation,
                    }

    def _render_waterfall_plot(
        self,
        shap_explanation: Any,
        prediction_label: str,
        prediction_id: uuid.UUID,
    ) -> str:
        """Render a local SHAP waterfall PNG safely using Agg (no plt.show)."""
        filename = f"shap_waterfall_{prediction_id}.png"
        self._artifacts_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._artifacts_dir / filename

        with _PLOT_LOCK:
            plt.figure(figsize=(10, 6))
            shap.waterfall_plot(shap_explanation, show=False)
            plt.title(f"SHAP Explanation - {prediction_label}")
            plt.tight_layout()
            plt.savefig(str(out_path), dpi=300, bbox_inches="tight")
            plt.close()

        return filename

    def explain_and_store(
        self,
        session: Any,
        features: dict[str, Any] | None = None,
        prediction_id: uuid.UUID | None = None,
        generate_plot: bool = False,
    ) -> tuple[PredictionRecord, ShapExplanationRecord]:
        """Generate local SHAP explanation and persist it in NeonDB."""
        prediction_record: PredictionRecord | None = None

        if prediction_id is not None:
            prediction_record = session.get(PredictionRecord, prediction_id)
            if prediction_record is None:
                raise LookupError(f"Prediction '{prediction_id}' not found")
            if features is None:
                features = prediction_record.features_dict()

        if features is None:
            raise ValueError("Student features or prediction_id must be provided")

        student_df = self._prediction_service.build_dataframe(features)
        model, preprocessor, model_name, model_version = (
            artifact_manager.get_artifacts()
        )
        scaled_arr = preprocessor.transform(student_df[FEATURE_NAMES])
        scaled_map = {
            col: float(scaled_arr[0][idx]) for idx, col in enumerate(FEATURE_NAMES)
        }

        shap_result = self._explain_with_fallback(student_df)

        if prediction_record is None:
            predicted_class = 1 if shap_result["prediction"] == "Placed" else 0
            placement_probability: float | None = None
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(scaled_arr)
                classes = list(getattr(model, "classes_", [0, 1]))
                if 1 in classes:
                    placement_probability = round(
                        float(probs[0][classes.index(1)]), 6
                    )

            prediction_record = PredictionRecord(
                study_hours=float(features["study_hours"]),
                attendance=float(features["attendance"]),
                sleep_hours=float(features["sleep_hours"]),
                internet_usage=float(features["internet_usage"]),
                assignments_completed=int(features["assignments_completed"]),
                previous_score=float(features["previous_score"]),
                predicted_class=predicted_class,
                prediction_label=shap_result["prediction"],
                placement_probability=placement_probability,
                model_name=model_name,
                model_version=model_version,
            )
            session.add(prediction_record)
            session.flush()

        contributions: list[dict[str, Any]] = []
        importance_df: pd.DataFrame = shap_result["feature_importance"]
        for _, row in importance_df.iterrows():
            feat_name = str(row["Feature"])
            contributions.append(
                {
                    "feature": feat_name,
                    "raw_value": features[feat_name],
                    "scaled_value": round(scaled_map[feat_name], 6),
                    "shap_value": float(row["SHAP Value"]),
                    "impact": str(row["Impact"]),
                    "absolute_impact": float(row["Absolute Impact"]),
                }
            )

        plot_filename: str | None = None
        if generate_plot:
            plot_filename = self._render_waterfall_plot(
                shap_result["shap_explanation"],
                shap_result["prediction"],
                prediction_record.id,
            )

        existing = prediction_record.explanation
        if existing is not None:
            existing.base_value = float(shap_result["base_value"])
            existing.prediction_label = str(shap_result["prediction"])
            existing.feature_contributions = contributions
            if plot_filename is not None:
                existing.waterfall_plot_path = plot_filename
            explanation_record = existing
        else:
            explanation_record = ShapExplanationRecord(
                prediction_id=prediction_record.id,
                base_value=float(shap_result["base_value"]),
                prediction_label=str(shap_result["prediction"]),
                feature_contributions=contributions,
                waterfall_plot_path=plot_filename,
            )
            session.add(explanation_record)

        session.commit()
        session.refresh(prediction_record)
        session.refresh(explanation_record)
        return prediction_record, explanation_record


class GlobalExplanationService:
    """Serves global SHAP feature importance CSV and generated SHAP PNG plots."""

    def __init__(
        self,
        artifacts_dir: Path | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self._artifacts_dir = artifacts_dir or Config.ARTIFACTS_DIR
        self._base_dir = base_dir or Config.BASE_DIR

    def configure(self, artifacts_dir: Path, base_dir: Path) -> None:
        """Update service paths from application configuration."""
        self._artifacts_dir = artifacts_dir
        self._base_dir = base_dir

    def get_global_explanations(self, refresh: bool = False) -> dict[str, Any]:
        """Return global SHAP feature importance and available SHAP plot metadata."""
        csv_path = self._artifacts_dir / "global_shap_importance.csv"

        if refresh or not csv_path.is_file():
            with artifact_manager.read_lock():
                with _PLOT_LOCK:
                    with _project_cwd(self._base_dir):
                        GlobalShapExplainer().generate_global_explanation()

        if not csv_path.is_file():
            raise ArtifactNotReadyError(
                f"Global SHAP importance CSV not found at {csv_path}"
            )

        df = pd.read_csv(csv_path)
        importance = [
            {
                "feature": str(row["Feature"]),
                "mean_absolute_shap": float(row["Mean Absolute SHAP"]),
            }
            for _, row in df.iterrows()
        ]

        plots = []
        if self._artifacts_dir.is_dir():
            for path in sorted(self._artifacts_dir.glob("shap_*.png")):
                stat = path.stat()
                plots.append(
                    {
                        "filename": path.name,
                        "size_bytes": stat.st_size,
                        "updated_at": datetime.fromtimestamp(
                            stat.st_mtime, tz=timezone.utc
                        ).isoformat(),
                        "url": f"/explanations/global/plots/{path.name}",
                    }
                )

        stat = csv_path.stat()
        return {
            "source_csv": csv_path.name,
            "updated_at": datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).isoformat(),
            "feature_importance": importance,
            "plots": plots,
        }

    def resolve_plot_path(self, filename: str) -> Path:
        """Safely resolve a SHAP PNG filename inside artifacts/."""
        safe_name = secure_filename(filename)
        if (
            not safe_name
            or safe_name != filename
            or not safe_name.startswith("shap_")
            or not safe_name.endswith(".png")
        ):
            raise ValueError("Invalid SHAP plot filename")

        resolved = (self._artifacts_dir / safe_name).resolve()
        artifacts_root = self._artifacts_dir.resolve()
        if resolved.parent != artifacts_root or not resolved.is_file():
            raise FileNotFoundError(f"SHAP plot '{safe_name}' not found")

        return resolved


class TrainingService:
    """Runs TrainPipeline asynchronously, tracks state in NeonDB, and reloads cache."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="train-worker"
        )
        self._submit_lock = threading.Lock()

    def trigger_training(
        self,
        session: Any,
        triggered_by: str = "api",
        refresh_global_shap: bool = True,
    ) -> TrainingJob:
        """Create a queued TrainingJob in NeonDB and dispatch background execution."""
        with self._submit_lock:
            active_stmt = (
                select(TrainingJob)
                .where(TrainingJob.status.in_(["queued", "running"]))
                .order_by(desc(TrainingJob.created_at))
                .limit(1)
            )
            active_job = session.execute(active_stmt).scalar_one_or_none()
            if active_job is not None:
                raise ConflictError(
                    "A training job is already in progress",
                    details={
                        "active_job_id": str(active_job.id),
                        "status": active_job.status,
                    },
                )

            job = TrainingJob(
                status="queued",
                triggered_by=triggered_by[:64],
                refresh_global_shap=refresh_global_shap,
            )
            session.add(job)
            session.commit()
            session.refresh(job)

            self._executor.submit(self._execute_job, job.id)
            return job

    def _execute_job(self, job_id: uuid.UUID) -> None:
        """Background worker executing TrainPipeline + GlobalShap + cache reload."""
        with db_manager.session_scope() as session:
            job = session.get(TrainingJob, job_id)
            if job is None:
                return
            job.status = "running"
            job.started_at = utcnow()
            refresh_global_shap = job.refresh_global_shap

        try:
            with _project_cwd(artifact_manager._base_dir):
                pipeline = TrainPipeline()
                raw_report = pipeline.start_training()

                if refresh_global_shap:
                    with _PLOT_LOCK:
                        GlobalShapExplainer().generate_global_explanation()

            reload_meta = artifact_manager.reload()
            clean_report = _to_json_safe(raw_report)

            best_f1: float | None = None
            best_report_name: str | None = None
            if isinstance(clean_report, dict):
                for name, metrics in clean_report.items():
                    if isinstance(metrics, dict) and "F1 Score" in metrics:
                        score = float(metrics["F1 Score"])
                        if best_f1 is None or score > best_f1:
                            best_f1 = score
                            best_report_name = name

            resolved_model_name = best_report_name or reload_meta.get("model_name")

            with db_manager.session_scope() as session:
                job = session.get(TrainingJob, job_id)
                if job is not None:
                    job.status = "completed"
                    job.model_report = clean_report
                    job.best_model_name = resolved_model_name
                    job.best_f1_score = best_f1
                    job.completed_at = utcnow()

            logging.info(
                f"Training job {job_id} completed; cached model reloaded: {reload_meta}"
            )
        except Exception as exc:
            logging.exception(f"Training job {job_id} failed")
            with db_manager.session_scope() as session:
                job = session.get(TrainingJob, job_id)
                if job is not None:
                    job.status = "failed"
                    job.error_message = str(exc)
                    job.completed_at = utcnow()

    def get_job(self, session: Any, job_id: uuid.UUID) -> TrainingJob | None:
        """Retrieve a TrainingJob by UUID."""
        return session.get(TrainingJob, job_id)


prediction_service = PredictionService()
explanation_service = ExplanationService()
global_explanation_service = GlobalExplanationService()
training_service = TrainingService()
