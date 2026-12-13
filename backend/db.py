"""Database engine, NeonDB pooling configuration, and session management."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Generator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, scoped_session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import normalize_database_url
from src.logger import logging


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for all ORM models."""


class DatabaseManager:
    """Manages SQLAlchemy engine, session lifecycle, and NeonDB health checks."""

    def __init__(self) -> None:
        self.engine: Engine | None = None
        self.session_factory: scoped_session[Session] | None = None

    def init_app(self, app_config: dict[str, Any]) -> None:
        """Create the SQLAlchemy engine and scoped session factory."""
        if self.session_factory is not None:
            self.session_factory.remove()
        if self.engine is not None:
            self.engine.dispose()

        db_url = normalize_database_url(app_config.get("DATABASE_URL"))
        echo = bool(app_config.get("DB_ECHO", False))

        if db_url.startswith("sqlite"):
            connect_args = {"check_same_thread": False}
            if db_url in {"sqlite://", "sqlite:///:memory:"}:
                self.engine = create_engine(
                    db_url,
                    echo=echo,
                    connect_args=connect_args,
                    poolclass=StaticPool,
                )
            else:
                self.engine = create_engine(
                    db_url,
                    echo=echo,
                    connect_args=connect_args,
                )
        else:
            # NeonDB serverless Postgres closes idle connections aggressively;
            # pool_pre_ping and short pool_recycle prevent stale connection errors.
            self.engine = create_engine(
                db_url,
                echo=echo,
                pool_pre_ping=True,
                pool_size=int(app_config.get("DB_POOL_SIZE", 5)),
                max_overflow=int(app_config.get("DB_MAX_OVERFLOW", 10)),
                pool_recycle=int(app_config.get("DB_POOL_RECYCLE", 300)),
                pool_timeout=int(app_config.get("DB_POOL_TIMEOUT", 30)),
                connect_args={
                    "connect_timeout": 10,
                    "application_name": "xai-student-academic-prediction",
                },
            )

        factory = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
        self.session_factory = scoped_session(factory)
        logging.info("Database engine initialized")

    def create_tables(self) -> None:
        """Create database tables if they do not already exist."""
        if self.engine is None:
            raise RuntimeError("Database engine is not initialized")

        # Import models so metadata is populated before create_all.
        import backend.models  # noqa: F401

        Base.metadata.create_all(bind=self.engine)
        logging.info("Database tables verified/created")

    def get_session(self) -> Session:
        """Return a thread/request-scoped SQLAlchemy session."""
        if self.session_factory is None:
            raise RuntimeError("Database session factory is not initialized")
        return self.session_factory()

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """Provide a transactional scope for background jobs and non-request callers."""
        if self.session_factory is None:
            raise RuntimeError("Database session factory is not initialized")

        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            self.session_factory.remove()

    def remove_session(self, _exception: BaseException | None = None) -> None:
        """Tear down scoped session at the end of a request."""
        if self.session_factory is not None:
            self.session_factory.remove()

    def check_health(self) -> dict[str, Any]:
        """Run ``SELECT 1`` against NeonDB and report connectivity and latency."""
        if self.engine is None:
            return {"connected": False, "error": "Database engine not initialized"}

        start = time.perf_counter()
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return {"connected": True, "latency_ms": latency_ms}
        except Exception as exc:
            logging.exception("Database health check failed")
            return {"connected": False, "error": str(exc)}


db_manager = DatabaseManager()
