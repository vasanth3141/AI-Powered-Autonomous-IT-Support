"""SQLAlchemy engine and session management supporting SQLite and PostgreSQL."""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config.settings import get_settings


class Base(DeclarativeBase):
    """Declarative base for all SQLAlchemy ORM models."""


def normalize_database_url(database_url: str) -> str:
    """Ensure standard postgres:// or postgresql:// URLs use the psycopg3 driver."""
    if database_url.startswith("postgres://"):
        return "postgresql+psycopg://" + database_url.removeprefix("postgres://")
    if database_url.startswith("postgresql://"):
        return "postgresql+psycopg://" + database_url.removeprefix("postgresql://")
    return database_url


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine for the configured SQLite or PostgreSQL URL."""
    raw_url = database_url or get_settings().database_url
    url = normalize_database_url(raw_url)
    connect_args: dict[str, object] = {}
    engine_kwargs: dict[str, object] = {"future": True}

    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        if url.startswith("sqlite:///") and not url.endswith(":memory:"):
            db_path = Path(url.removeprefix("sqlite:///"))
            db_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        engine_kwargs["pool_pre_ping"] = True

    return create_engine(url, connect_args=connect_args, **engine_kwargs)


engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, class_=Session)


def init_db(target_engine: Engine | None = None) -> None:
    """Create database tables if they do not exist (thin-slice & test helper)."""
    import backend.database.models  # noqa: F401

    Base.metadata.create_all(bind=target_engine or engine)


def get_session_factory() -> sessionmaker[Session]:
    """FastAPI dependency returning the active SQLAlchemy sessionmaker."""
    return SessionLocal


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
