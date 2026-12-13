"""Application configuration for the XAI Student Academic Prediction backend."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

FEATURE_NAMES = [
    "study_hours",
    "attendance",
    "sleep_hours",
    "internet_usage",
    "assignments_completed",
    "previous_score",
]


def normalize_database_url(raw_url: str | None) -> str:
    """Normalize a PostgreSQL/NeonDB connection string for SQLAlchemy + psycopg3.

    Ensures the ``postgresql+psycopg://`` dialect prefix is used and preserves
    or enforces ``sslmode=require`` for remote NeonDB hosts.
    """
    if not raw_url:
        raise ValueError(
            "DATABASE_URL is not set. Configure a NeonDB PostgreSQL connection string in .env."
        )

    url = raw_url.strip()
    if url.startswith("sqlite"):
        return url

    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    elif url.startswith("postgresql+psycopg2://"):
        url = "postgresql+psycopg://" + url[len("postgresql+psycopg2://") :]

    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    query = parse_qs(parsed.query, keep_blank_values=True)

    # NeonDB requires TLS; enforce sslmode=require for non-local hosts if omitted.
    is_local = hostname in {"localhost", "127.0.0.1", "::1", ""}
    if not is_local and "sslmode" not in query:
        query["sslmode"] = ["require"]

    encoded_query = urlencode(query, doseq=True)
    return urlunparse(parsed._replace(query=encoded_query))


class Config:
    """Default production/development Flask configuration."""

    BASE_DIR: Path = BASE_DIR
    ARTIFACTS_DIR: Path = Path(
        os.getenv("ARTIFACTS_DIR", str(BASE_DIR / "artifacts"))
    ).resolve()
    MODEL_PATH: Path = ARTIFACTS_DIR / "model.pkl"
    PREPROCESSOR_PATH: Path = ARTIFACTS_DIR / "preprocessor.pkl"
    GLOBAL_SHAP_CSV_PATH: Path = ARTIFACTS_DIR / "global_shap_importance.csv"

    DATABASE_URL: str | None = os.getenv("DATABASE_URL")
    DB_POOL_SIZE: int = int(os.getenv("DB_POOL_SIZE", "5"))
    DB_MAX_OVERFLOW: int = int(os.getenv("DB_MAX_OVERFLOW", "10"))
    DB_POOL_RECYCLE: int = int(os.getenv("DB_POOL_RECYCLE", "300"))
    DB_POOL_TIMEOUT: int = int(os.getenv("DB_POOL_TIMEOUT", "30"))
    DB_ECHO: bool = os.getenv("DB_ECHO", "false").lower() == "true"

    CORS_ORIGINS: str | list[str] = (
        [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
        if os.getenv("CORS_ORIGINS", "*") != "*"
        else "*"
    )

    AUTO_CREATE_TABLES: bool = os.getenv("AUTO_CREATE_TABLES", "true").lower() == "true"
    JSON_SORT_KEYS: bool = False
    TESTING: bool = False


class TestingConfig(Config):
    """Configuration overrides for automated tests."""

    TESTING: bool = True
    DATABASE_URL: str = os.getenv("TEST_DATABASE_URL", "sqlite:///:memory:")
    AUTO_CREATE_TABLES: bool = True
