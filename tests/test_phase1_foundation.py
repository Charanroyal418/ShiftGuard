"""Phase 1 Foundation tests for FastAPI, configuration, SQLAlchemy DB, and error handling."""

import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import PROJECT_ROOT, Settings, get_settings
from backend.app.db.database import ResearchEventLog, build_engine, init_db
from backend.app.main import create_app


def test_required_directories_exist():
    expected = [
        "frontend",
        "backend",
        "datasets",
        "data_processing",
        "model_training",
        "model_evaluation",
        "saved_models",
        "reliability_experiments",
        "explainability",
        "cardiac_investigations",
        "rag",
        "tests",
        "docs",
    ]
    for folder in expected:
        assert (PROJECT_ROOT / folder).is_dir(), f"Missing directory: {folder}"


def test_health_and_system_status():
    app = create_app()
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["app_name"] == "ShiftGuard"

        r_status = client.get("/api/v1/system/status")
        assert r_status.status_code == 200
        st = r_status.json()
        assert "not clinically validated" in st["research_notice"].lower()
        modules = {m["name"]: m for m in st["modules"]}
        assert modules["foundation_api"]["status"] == "ready"
        assert modules["acute_mi_vs_panic_research"]["status"] == "disabled_no_paired_data"


def test_active_model_returns_503_before_phase3():
    with tempfile.TemporaryDirectory() as empty_dir:
        empty_settings = Settings(saved_models_dir=Path(empty_dir))
        app = create_app(settings_override=empty_settings)
        with TestClient(app) as client:
            res = client.get("/api/v1/models/active")
            assert res.status_code == 503
            err = res.json()["error"]
            assert err["code"] == "model_not_trained"


def test_sqlite_db_initialization():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_phase1.db"
        eng = build_engine(f"sqlite:///{db_path.as_posix()}")
        init_db(eng)
        assert db_path.exists()
        assert "research_event_logs" in ResearchEventLog.__tablename__
        eng.dispose()


def test_settings_do_not_require_paid_api_keys():
    settings = get_settings()
    assert settings.app_name == "ShiftGuard"
    assert os.path.basename(settings.datasets_dir) == "datasets"
