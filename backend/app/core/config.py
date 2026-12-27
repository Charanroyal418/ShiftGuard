"""Centralized environment-backed configuration for ShiftGuard."""

import json
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    app_name: str = Field(default="ShiftGuard", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    app_version: str = Field(default="0.2.0", alias="APP_VERSION")
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    database_url: str = Field(
        default=f"sqlite:///{(PROJECT_ROOT / 'datasets' / 'shiftguard.db').as_posix()}",
        alias="DATABASE_URL",
    )
    cors_origins: str = Field(
        default="http://127.0.0.1:5173,http://localhost:5173",
        alias="CORS_ORIGINS",
    )

    datasets_dir: Path = Field(default=PROJECT_ROOT / "datasets", alias="DATASETS_DIR")
    saved_models_dir: Path = Field(default=PROJECT_ROOT / "saved_models", alias="SAVED_MODELS_DIR")
    rag_docs_dir: Path = Field(default=PROJECT_ROOT / "datasets" / "evidence" / "raw", alias="RAG_DOCS_DIR")
    evidence_manifest_path: Path = Field(
        default=PROJECT_ROOT / "datasets" / "evidence" / "evidence_manifest.json",
        alias="EVIDENCE_MANIFEST_PATH",
    )
    evidence_index_dir: Path = Field(
        default=PROJECT_ROOT / "datasets" / "evidence" / "index",
        alias="EVIDENCE_INDEX_DIR",
    )
    phase7_config_path: Path = Field(
        default=PROJECT_ROOT / "configs" / "phase7_backend_rag.json",
        alias="PHASE7_CONFIG_PATH",
    )

    max_request_bytes: int = Field(default=262144, alias="MAX_REQUEST_BYTES")
    max_batch_size: int = Field(default=32, alias="MAX_BATCH_SIZE")
    request_timeout_sec: int = Field(default=30, alias="REQUEST_TIMEOUT_SEC")
    rate_limit_per_minute: int = Field(default=120, alias="RATE_LIMIT_PER_MINUTE")
    persist_predictions_by_default: bool = Field(default=False, alias="PERSIST_PREDICTIONS_BY_DEFAULT")

    allow_external_llm: bool = Field(default=False, alias="SHIFTGUARD_ALLOW_EXTERNAL_LLM")
    llm_provider: str = Field(default="none", alias="SHIFTGUARD_LLM_PROVIDER")
    llm_model: str = Field(default="gpt-4o-mini", alias="SHIFTGUARD_LLM_MODEL")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def load_phase7_json(self) -> dict:
        if self.phase7_config_path.is_file():
            return json.loads(self.phase7_config_path.read_text(encoding="utf-8"))
        return {}


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    os.makedirs(settings.datasets_dir, exist_ok=True)
    os.makedirs(settings.saved_models_dir, exist_ok=True)
    return settings
