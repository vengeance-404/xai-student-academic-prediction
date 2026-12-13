# XAI Student Academic Placement Prediction

An end-to-end **Explainable AI (XAI)** machine learning project that predicts student placement outcomes (`Placed` / `Not Placed`) and explains every prediction locally and globally using **SHAP**, served via a **Flask** REST API backed by **NeonDB (serverless PostgreSQL)** with an interactive **HTML/JS frontend**.

---

## Features

- **ML Training & Inference Pipelines (`src/`):** Automated data ingestion, `StandardScaler` preprocessing, hyperparameter-tuned classification (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `XGBClassifier` via `GridSearchCV` scored on `f1_macro`), and prediction pipelines.
- **Explainable AI with SHAP:**
  - **Local explanations (`ModelExplainer`):** Per-student feature contributions (`SHAP Value`, `Impact`, `Absolute Impact`), base value, and optional waterfall plots (`artifacts/shap_waterfall_*.png`).
  - **Global explanations (`GlobalShapExplainer`):** Mean absolute SHAP importance (`artifacts/global_shap_importance.csv`) and summary/bar plots (`artifacts/shap_feature_importance.png`, `artifacts/shap_summary.png`).
- **Flask REST API (`backend/`):** Input validation, CORS support, thread-safe cached model/preprocessor reloading after retraining, background training jobs, and JSON error handling.
- **NeonDB Persistence (`backend/models.py`, `backend/db.py`):** SQLAlchemy 2.x + `psycopg` v3 connection pooling with `sslmode=require`, persisting prediction records, local SHAP explanations (`JSONB`), and async training job statuses.
- **Interactive Frontend (`frontend/index.html`):** Browser UI to enter student features, run predictions, inspect ranked SHAP contribution bars and waterfall plots, browse NeonDB prediction history, and view global SHAP charts.

---

## Project Structure

```text
xai-student-academic-prediction-main/
├── artifacts/                       # Trained model, scaler, split CSVs, SHAP CSV & PNGs
│   ├── model.pkl
│   ├── preprocessor.pkl
│   ├── data.csv / train.csv / test.csv
│   ├── global_shap_importance.csv
│   ├── shap_feature_importance.png
│   ├── shap_summary.png
│   └── shap_waterfall.png
├── backend/                         # Flask + NeonDB REST API
│   ├── app.py                       # App factory & server entrypoint
│   ├── config.py                    # Env config & NeonDB URL normalization (SSL + psycopg)
│   ├── db.py                        # SQLAlchemy engine, pooling, session & health checks
│   ├── models.py                    # ORM models: predictions, shap_explanations, training_jobs
│   ├── routes.py                    # REST API Blueprint & error handlers
│   ├── schemas.py                   # Feature bounds, UUID & pagination validation
│   ├── services.py                  # ArtifactManager cache, ML/SHAP & training services
│   └── schema.sql                   # Reference PostgreSQL DDL
├── frontend/
│   └── index.html                   # Zero-build interactive web UI
├── NoteBook/
│   ├── EDA.ipynb
│   ├── test.ipynb
│   └── data/
│       ├── student_dataset_10000_rows.csv
│       └── student_dataset_10000_rows_encoded.csv
├── src/
│   ├── exception.py                 # CustomException with script/line context
│   ├── logger.py                    # File logger (logs/)
│   ├── utils.py                     # Pickle save/load & model evaluation helpers
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   ├── model_trainer.py
│   │   └── model_explainer.py
│   └── pipeline/
│       ├── train_pipeline.py
│       ├── predict_pipeline.py
│       ├── explain_pipeline.py
│       ├── global_shap.py
│       └── shap_visualization.py
├── tests/
│   └── test_backend_api.py          # Pytest API test suite
├── .env.example                     # Environment variable template
└── requirements.txt
```

---

## Input Features & Target

| Field | Type | Validation Range | Description |
|---|---|---|---|
| `study_hours` | float | `0` – `24` | Daily study hours |
| `attendance` | float | `0` – `100` | Attendance percentage |
| `sleep_hours` | float | `0` – `24` | Daily sleep hours |
| `internet_usage` | float | `0` – `24` | Daily internet usage hours |
| `assignments_completed` | int | `0` – `1000` | Number of assignments completed |
| `previous_score` | float | `0` – `100` | Previous academic score |

- **Target (`placement_status`):** `1` → `"Placed"`, `0` → `"Not Placed"` (`exam_score` is excluded during feature transformation in `src/components/data_transformation.py`).

---

## Database Schema (NeonDB / PostgreSQL)

Tables are auto-created on startup when `AUTO_CREATE_TABLES=true` (also documented in `backend/schema.sql`):

1. **`predictions`**: Stores input features, `predicted_class`, `prediction_label`, `placement_probability`, `model_name`, `model_version`, and `created_at`.
2. **`shap_explanations`**: Linked 1-to-1 via `prediction_id` (`ON DELETE CASCADE`), storing `base_value`, `prediction_label`, `feature_contributions` (`JSONB`), and optional `waterfall_plot_path`.
3. **`training_jobs`**: Tracks background `TrainPipeline` runs (`queued` → `running` → `completed` / `failed`), `best_model_name`, `best_f1_score`, `model_report` (`JSONB`), and `error_message`.

---

## Setup & Running Locally

### 1. Create a Virtual Environment & Install Dependencies

```powershell
# Python 3.10 recommended
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure NeonDB Environment Variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your NeonDB PostgreSQL connection string:

```env
DATABASE_URL=postgresql://USER:PASSWORD@ep-your-endpoint.aws.neon.tech/neondb?sslmode=require
```

*(For quick local testing without NeonDB, you can temporarily set `DATABASE_URL=sqlite:///db.sqlite3`.)*

### 3. Run the Flask Backend

```powershell
.\.venv\Scripts\python.exe -m backend.app
```

The API starts on `http://127.0.0.1:5000`.

For production WSGI deployment (Linux/macOS):

```bash
gunicorn "backend.app:create_app()" --bind 0.0.0.0:5000 --workers 1 --threads 4
```

### 4. Run the Frontend UI

In a second terminal:

```powershell
.\.venv\Scripts\python.exe -m http.server 8080 --bind 127.0.0.1 --directory frontend
```

Open **http://127.0.0.1:8080/** in your browser.

---

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API metadata and available endpoint list |
| `GET` | `/health` | Verifies API readiness, cached model/preprocessor, and NeonDB connectivity (`SELECT 1`) |
| `POST` | `/predict` | Validates student features, predicts placement, stores record in NeonDB (`201`) |
| `POST` | `/explain` | Generates local SHAP explanation for raw features or an existing `prediction_id` (`201`) |
| `GET` | `/explanations/global` | Returns `global_shap_importance.csv` data and `artifacts/shap_*.png` URLs (`?refresh=true` to regenerate) |
| `GET` | `/explanations/global/plots/<filename>` | Serves generated `shap_*.png` plots |
| `GET` | `/predictions` | Paginated prediction history (`?limit=20&offset=0&prediction=Placed&include_explanation=true`) |
| `GET` | `/predictions/<id>` | Fetches a stored prediction and its local SHAP explanation |
| `POST` | `/train` | Queues background `TrainPipeline` (+ optional global SHAP refresh) and reloads cached artifacts (`202`) |
| `GET` | `/train/status/<job_id>` | Polls training job status, metrics, and best model info |

### Example Requests (PowerShell)

```powershell
# Health check
Invoke-RestMethod http://127.0.0.1:5000/health

# Predict placement
$body = '{"study_hours":6,"attendance":85,"sleep_hours":7,"internet_usage":4,"assignments_completed":9,"previous_score":75}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/predict -ContentType "application/json" -Body $body

# Predict & explain with waterfall plot
$explainBody = '{"study_hours":6,"attendance":85,"sleep_hours":7,"internet_usage":4,"assignments_completed":9,"previous_score":75,"generate_plot":true}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/explain -ContentType "application/json" -Body $explainBody
```

---

## Running ML Scripts & Tests

### Automated Backend Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/test_backend_api.py
```

### Standalone ML / SHAP CLI Scripts

```powershell
# Train models and generate artifacts/model.pkl + artifacts/preprocessor.pkl
.\.venv\Scripts\python.exe -m src.pipeline.train_pipeline

# Run sample prediction
.\.venv\Scripts\python.exe -m src.pipeline.predict_pipeline

# Run sample local SHAP explanation
.\.venv\Scripts\python.exe -m src.pipeline.explain_pipeline

# Regenerate global SHAP CSV and summary/bar PNGs
.\.venv\Scripts\python.exe -m src.pipeline.global_shap
```
