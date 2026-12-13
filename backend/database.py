"""SQLAlchemy persistence schema, transactional helpers, migrations & env validation.

Supports PostgreSQL in persistent production deployments and SQLite locally,
with startup environment validation and strict secret masking (never logs
database passwords or API keys).
"""

from __future__ import annotations

import os
import re
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import urlparse, urlunparse

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    create_engine,
    text,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker

DEFAULT_PG_URL = "postgresql://postgres:postgres@localhost:5432/nexustwin"
SQLITE_FALLBACK_URL = "sqlite:///./results/nexustwin.db"
DATABASE_URL = os.getenv("DATABASE_URL", SQLITE_FALLBACK_URL if not os.getenv("DATABASE_URL") else os.getenv("DATABASE_URL", DEFAULT_PG_URL))


def mask_database_url(url: str) -> str:
    """Masks any password inside a SQLAlchemy/PostgreSQL connection string."""
    if not url:
        return ""
    if url.startswith("sqlite"):
        return url
    try:
        parsed = urlparse(url)
        if parsed.password:
            netloc = parsed.netloc
            masked_netloc = re.sub(r":([^:@]+)@", ":***@", netloc, count=1)
            return urlunparse(parsed._replace(netloc=masked_netloc))
        return url
    except Exception:
        return "<masked-db-url>"


def validate_environment() -> Dict[str, Any]:
    """Validates startup environment configuration without exposing secrets."""
    raw_db = os.getenv("DATABASE_URL", SQLITE_FALLBACK_URL)
    sumo_home = os.getenv("SUMO_HOME", "")
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    maps_key = os.getenv("VITE_GOOGLE_MAPS_API_KEY", "")
    ws_url = os.getenv("FASTAPI_WS_URL", "ws://localhost:8000/ws/simulation")

    warnings: List[str] = []
    if not sumo_home or not os.path.isdir(sumo_home):
        warnings.append("SUMO_HOME is unset or not a local directory; relying on system PATH for sumo.")
    if gemini_key in ("", "YOUR_GEMINI_API_KEY"):
        gemini_status = "placeholder_or_unset"
    else:
        gemini_status = "configured_redacted"

    return {
        "valid": True,
        "database_backend": "postgresql" if "postgresql" in ACTIVE_DATABASE_URL else "sqlite_fallback",
        "database_url_masked": mask_database_url(ACTIVE_DATABASE_URL),
        "configured_database_url_masked": mask_database_url(raw_db),
        "sumo_home_set": bool(sumo_home),
        "sumo_home_exists": bool(sumo_home and os.path.isdir(sumo_home)),
        "ws_url": ws_url,
        "gemini_api_key_status": gemini_status,
        "maps_api_key_status": "configured_redacted" if maps_key else "unset",
        "warnings": warnings,
    }


def _create_resilient_engine():
    os.makedirs("results", exist_ok=True)
    url = os.getenv("DATABASE_URL", DEFAULT_PG_URL)
    if url.startswith("sqlite"):
        eng = create_engine(url, connect_args={"check_same_thread": False}, future=True)
        return eng, url
    try:
        eng = create_engine(url, future=True, pool_pre_ping=True, connect_args={"connect_timeout": 2})
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        return eng, url
    except Exception:
        eng = create_engine(
            SQLITE_FALLBACK_URL,
            connect_args={"check_same_thread": False},
            future=True,
        )
        return eng, SQLITE_FALLBACK_URL


Base = declarative_base()
engine, ACTIVE_DATABASE_URL = _create_resilient_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
_db_write_lock = threading.Lock()


class SchemaMigration(Base):
    __tablename__ = "schema_migrations"
    id = Column(Integer, primary_key=True, index=True)
    version = Column(String(64), unique=True, nullable=False)
    description = Column(String(256), nullable=False)
    applied_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class SimulationRun(Base):
    __tablename__ = "simulation_runs"
    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    scenario_name = Column(String(128), nullable=False)
    controller = Column(String(32), nullable=False)
    weather = Column(String(16), nullable=False)
    seed = Column(Integer, nullable=False)
    duration_sec = Column(Float, nullable=False)
    avg_waiting_time_sec = Column(Float, nullable=False)
    avg_queue_length = Column(Float, nullable=False)
    avg_speed_kmh = Column(Float, nullable=False)
    throughput_vehicles = Column(Integer, nullable=False)
    total_co2_kg = Column(Float, nullable=False)
    total_fuel_l = Column(Float, nullable=False)
    emergency_delay_sec = Column(Float, default=0.0)
    config_json = Column(JSON, nullable=False)


class SignalDecisionLog(Base):
    __tablename__ = "signal_decisions"
    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, index=True)
    sim_time = Column(Float, nullable=False)
    controller = Column(String(32), nullable=False)
    action = Column(String(32), nullable=False)
    previous_phase = Column(String(32), nullable=False)
    next_phase = Column(String(32), nullable=False)
    reason = Column(String(512), nullable=False)
    factors_json = Column(JSON, nullable=False)


class TrafficMetricRecord(Base):
    __tablename__ = "traffic_metrics"
    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, index=True, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    sim_time = Column(Float, nullable=False)
    weather = Column(String(16), nullable=False)
    phase = Column(String(24), nullable=False)
    active_vehicles = Column(Integer, nullable=False)
    total_queue = Column(Integer, nullable=False)
    ns_queue = Column(Integer, nullable=False)
    ew_queue = Column(Integer, nullable=False)
    avg_speed_kmh = Column(Float, nullable=False)
    avg_wait_sec = Column(Float, nullable=False)
    throughput_vph = Column(Float, nullable=False)
    co2_rate_gps = Column(Float, nullable=False)
    fuel_rate_mlps = Column(Float, nullable=False)


class PredictionRecord(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, index=True, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    sim_time = Column(Float, nullable=False)
    horizon_sec = Column(Integer, nullable=False)
    pred_total_vehicles = Column(Float, nullable=False)
    pred_ns_queue = Column(Float, nullable=False)
    pred_ew_queue = Column(Float, nullable=False)
    pred_avg_speed_kmh = Column(Float, nullable=False)
    gnn_ns_pressure = Column(Float, default=0.0)
    gnn_ew_pressure = Column(Float, default=0.0)


class ControllerConfigRecord(Base):
    __tablename__ = "controller_configs"
    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    controller = Column(String(32), nullable=False)
    active_variant = Column(String(32), nullable=False)
    use_lstm = Column(Boolean, default=True)
    use_gnn = Column(Boolean, default=True)
    weather = Column(String(16), nullable=False)
    demand_multiplier = Column(Float, nullable=False)
    emergency_priority_enabled = Column(Boolean, default=True)
    seed = Column(Integer, nullable=False)
    config_json = Column(JSON, nullable=False)


class BenchmarkResultRecord(Base):
    __tablename__ = "benchmark_results"
    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    benchmark_name = Column(String(64), nullable=False, index=True)
    scenario = Column(String(64), nullable=False)
    strategy = Column(String(64), nullable=False)
    seeds_json = Column(JSON, nullable=False)
    metrics_json = Column(JSON, nullable=False)
    stats_json = Column(JSON, nullable=False)


class ModelEvaluationRecord(Base):
    __tablename__ = "model_evaluations"
    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    model_type = Column(String(32), nullable=False)  # lstm | gnn | dqn | ppo | full_ppo
    dataset = Column(String(128), nullable=False)
    metrics_json = Column(JSON, nullable=False)
    hyperparams_json = Column(JSON, nullable=False)


@contextmanager
def db_transaction() -> Iterator[Session]:
    """Transactional DB context manager with thread-safe write lock and rollback."""
    with _db_write_lock:
        session = SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


MIGRATIONS = [
    ("v1_core_simulation_tables", "Create simulation_runs, signal_decisions, model_evaluations"),
    ("v2_phase10_telemetry_predictions_configs_benchmarks", "Add traffic_metrics, predictions, controller_configs, benchmark_results, schema_migrations"),
]


def run_migrations() -> List[str]:
    """Creates missing tables and records idempotent migration versions atomically."""
    Base.metadata.create_all(bind=engine)
    applied_now: List[str] = []
    with db_transaction() as db:
        existing = {row[0] for row in db.query(SchemaMigration.version).all()}
        for ver, desc in MIGRATIONS:
            if ver not in existing:
                db.add(SchemaMigration(version=ver, description=desc))
                applied_now.append(ver)
    return applied_now


def init_db() -> None:
    run_migrations()
