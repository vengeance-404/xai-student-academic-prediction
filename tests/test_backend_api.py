"""Pytest suite for the XAI Student Academic Prediction Flask backend."""

from __future__ import annotations

import os
import time
from unittest.mock import patch

import pytest

os.environ["SKIP_APP_AUTO_CREATE"] = "true"

from backend.app import create_app
from backend.config import TestingConfig
from backend.services import artifact_manager


@pytest.fixture()
def client():
    """Create a Flask test client backed by in-memory SQLite and real artifacts."""
    app = create_app(TestingConfig)
    with app.test_client() as test_client:
        yield test_client


def test_health_endpoint(client):
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.get_json()["status"] == "running"

    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["database"]["connected"] is True
    assert data["artifacts"]["ready"] is True
    assert data["artifacts"]["model_loaded"] is True


def test_predict_and_history_endpoints(client):
    payload = {
        "study_hours": 6,
        "attendance": 85,
        "sleep_hours": 7,
        "internet_usage": 4,
        "assignments_completed": 9,
        "previous_score": 75,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 201
    created = resp.get_json()
    assert created["prediction"] in {"Placed", "Not Placed"}
    assert created["predicted_class"] in {0, 1}
    assert created["features"]["study_hours"] == 6.0
    pred_id = created["id"]

    list_resp = client.get("/predictions?limit=10&offset=0")
    assert list_resp.status_code == 200
    listed = list_resp.get_json()
    assert listed["total"] >= 1
    assert any(item["id"] == pred_id for item in listed["items"])

    detail_resp = client.get(f"/predictions/{pred_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.get_json()
    assert detail["id"] == pred_id
    assert detail["explanation"] is None


def test_predict_validation_error(client):
    bad_payload = {
        "study_hours": -2,
        "attendance": 120,
        "sleep_hours": True,
        "internet_usage": 4,
        "assignments_completed": 2.5,
    }
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422
    data = resp.get_json()
    assert data["error"] == "Validation Error"
    assert "study_hours" in data["details"]
    assert "attendance" in data["details"]
    assert "sleep_hours" in data["details"]
    assert "assignments_completed" in data["details"]
    assert "previous_score" in data["details"]


def test_explain_endpoint_persists_local_shap(client):
    payload = {
        "study_hours": 6,
        "attendance": 85,
        "sleep_hours": 7,
        "internet_usage": 4,
        "assignments_completed": 9,
        "previous_score": 75,
        "generate_plot": False,
    }
    resp = client.post("/explain", json=payload)
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["prediction"] in {"Placed", "Not Placed"}
    assert isinstance(data["base_value"], float)
    assert len(data["feature_contributions"]) == 6
    assert data["feature_contributions"][0]["absolute_impact"] >= data["feature_contributions"][-1]["absolute_impact"]

    detail_resp = client.get(f"/predictions/{data['prediction_id']}")
    assert detail_resp.status_code == 200
    detail = detail_resp.get_json()
    assert detail["has_explanation"] is True
    assert detail["explanation"]["id"] == data["id"]

    conflict_resp = client.post(
        "/explain",
        json={"prediction_id": data["prediction_id"], "study_hours": 1},
    )
    assert conflict_resp.status_code == 422


def test_global_explanations_and_plot_serving(client):
    resp = client.get("/explanations/global")
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data["feature_importance"]) == 6
    assert any(p["filename"] == "shap_summary.png" for p in data["plots"])

    img_resp = client.get("/explanations/global/plots/shap_summary.png")
    assert img_resp.status_code == 200
    assert img_resp.mimetype == "image/png"

    bad_img = client.get("/explanations/global/plots/../../secrets.png")
    assert bad_img.status_code in {400, 404}


def test_train_trigger_and_status_with_mocked_pipeline(client):
    fake_report = {
        "XGBoost": {
            "Accuracy": 0.92,
            "Precision": 0.91,
            "Recall": 0.90,
            "F1 Score": 0.905,
            "Best Parameters": {"max_depth": 5},
        }
    }

    with patch("backend.services.TrainPipeline.start_training", return_value=fake_report), patch(
        "backend.services.GlobalShapExplainer.generate_global_explanation"
    ), patch.object(
        artifact_manager,
        "reload",
        return_value={"model_name": "XGBClassifier", "model_version": "abc123"},
    ):
        resp = client.post("/train", json={"refresh_global_shap": True})
        assert resp.status_code == 202
        job = resp.get_json()
        job_id = job["job_id"]

        # Wait briefly for background worker thread to finish
        final_status = None
        for _ in range(20):
            status_resp = client.get(f"/train/status/{job_id}")
            assert status_resp.status_code == 200
            final_status = status_resp.get_json()
            if final_status["status"] in {"completed", "failed"}:
                break
            time.sleep(0.05)

        assert final_status is not None
        assert final_status["status"] == "completed"
        assert final_status["best_model_name"] == "XGBoost"
        assert final_status["best_f1_score"] == 0.905
