"""Flask application factory and entrypoint."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from flask import Flask
from flask_cors import CORS

# Ensure project root is on sys.path so `src.*` and `backend.*` imports work
# regardless of the caller's working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import Config
from backend.db import db_manager
from backend.routes import api_bp
from backend.services import (
    artifact_manager,
    explanation_service,
    global_explanation_service,
)
from src.logger import logging


def create_app(config_object: type[Config] | dict[str, Any] = Config) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)

    if isinstance(config_object, dict):
        app.config.from_object(Config)
        app.config.update(config_object)
    else:
        app.config.from_object(config_object)

    CORS(
        app,
        resources={r"/*": {"origins": app.config.get("CORS_ORIGINS", "*")}},
    )

    base_dir = Path(app.config["BASE_DIR"])
    artifacts_dir = Path(app.config["ARTIFACTS_DIR"])
    model_path = Path(app.config["MODEL_PATH"])
    preprocessor_path = Path(app.config["PREPROCESSOR_PATH"])

    # Configure artifact cache & services
    artifact_manager.configure(
        base_dir=base_dir,
        artifacts_dir=artifacts_dir,
        model_path=model_path,
        preprocessor_path=preprocessor_path,
    )
    explanation_service.configure(artifacts_dir=artifacts_dir, base_dir=base_dir)
    global_explanation_service.configure(
        artifacts_dir=artifacts_dir, base_dir=base_dir
    )

    # Initialize NeonDB / SQLAlchemy engine & optionally create tables
    db_manager.init_app(app.config)
    if app.config.get("AUTO_CREATE_TABLES", True):
        db_manager.create_tables()

    # Pre-warm cached model/preprocessor if artifacts already exist
    if not app.config.get("TESTING", False):
        try:
            artifact_manager.ensure_loaded()
        except Exception as exc:
            logging.warning(f"Artifacts not pre-loaded at startup: {exc}")

    app.teardown_appcontext(db_manager.remove_session)
    app.register_blueprint(api_bp)

    logging.info("Flask backend application initialized successfully")
    return app


app = (
    create_app()
    if os.getenv("DATABASE_URL")
    and os.getenv("SKIP_APP_AUTO_CREATE", "false").lower() != "true"
    else None
)


if __name__ == "__main__":
    application = app or create_app()
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    application.run(host=host, port=port, debug=debug)
