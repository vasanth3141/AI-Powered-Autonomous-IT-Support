"""Integration tests for Alembic migrations, DB CRUD, pagination, filtering, and AuditLog."""

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy.orm import Session, sessionmaker

from backend.database.models import Incident
from backend.database.session import build_engine, normalize_database_url
from backend.services.audit_service import list_audit_logs, record_audit_event
from backend.services.incident_service import list_incidents


def test_alembic_upgrade_downgrade_and_schema(tmp_path: Path) -> None:
    db_url = os.getenv("TEST_POSTGRES_URL") or f"sqlite:///{(tmp_path / 'alembic_test.db').as_posix()}"
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "head")
    engine = build_engine(db_url)
    try:
        tables = set(inspect(engine).get_table_names())
        assert {
            "incidents",
            "analyses",
            "knowledge_documents",
            "action_approvals",
            "analysis_jobs",
            "audit_log",
            "alembic_version",
        }.issubset(tables)
    finally:
        engine.dispose()

    command.downgrade(cfg, "base")
    engine_after_down = build_engine(db_url)
    try:
        tables_after_down = set(inspect(engine_after_down).get_table_names())
        assert "incidents" not in tables_after_down
        assert "audit_log" not in tables_after_down
    finally:
        engine_after_down.dispose()

    command.upgrade(cfg, "head")


def test_postgres_url_normalization() -> None:
    assert normalize_database_url("postgres://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    assert normalize_database_url("postgresql://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    assert normalize_database_url("sqlite:///./storage/app.db") == "sqlite:///./storage/app.db"


def test_pagination_date_filtering_audit_and_rollback(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'crud_test.db').as_posix()}"
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")

    engine = build_engine(db_url)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, class_=Session)

    try:
        with SessionLocal() as db:
            now = datetime.now(timezone.utc)
            for idx in range(5):
                db.add(
                    Incident(
                        title=f"Incident {idx}",
                        description="Redacted log",
                        source="svc-a" if idx % 2 == 0 else "svc-b",
                        severity="critical" if idx < 2 else "medium",
                        category="database_connection",
                        status="analyzed",
                        created_at=now - timedelta(hours=idx),
                    )
                )
            db.commit()

            page1 = list_incidents(db, limit=2, offset=0)
            page2 = list_incidents(db, limit=2, offset=2)
            assert page1.total == 5
            assert len(page1.items) == 2
            assert len(page2.items) == 2
            assert page1.items[0].title != page2.items[0].title

            recent_only = list_incidents(db, start_date=now - timedelta(minutes=90))
            assert recent_only.total == 2

            record_audit_event(
                db,
                who="approver",
                what="action.approve",
                outcome="success",
                details="action_id=123",
            )
            audits = list_audit_logs(db, who="approver", what="action.approve")
            assert audits.total == 1
            assert audits.items[0].outcome == "success"

            # Transaction rollback safety
            db.add(
                Incident(
                    title="Rolled back",
                    description="Will rollback",
                    source="svc-x",
                    severity="low",
                    category="unknown",
                    status="open",
                )
            )
            db.rollback()
            assert list_incidents(db).total == 5
    finally:
        engine.dispose()
