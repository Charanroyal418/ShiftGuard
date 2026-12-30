"""FastAPI application entrypoint wiring Phases 4-7 research engines cleanly."""

from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.core.config import Settings, get_settings
from backend.app.core.errors import register_exception_handlers
from backend.app.core.logging_config import setup_logging
from backend.app.core.middleware import SafeguardMiddleware
from backend.app.db.database import init_db
from backend.app.routers import ami_panic, models, prediction, rag, system
from backend.app.services.prediction_service import PredictionService
from backend.app.services.rag_service import RagService
from backend.app.services.registry import ShiftGuardRegistry


def create_app(settings_override: Settings | None = None) -> FastAPI:
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        logger = setup_logging(settings.log_level)
        init_db()
        registry = ShiftGuardRegistry(settings)
        registry.startup_load()
        rag_svc = RagService(settings, registry)
        pred_svc = PredictionService(settings, registry, rag_svc)
        app_instance.state.registry = registry
        app_instance.state.rag_service = rag_svc
        app_instance.state.prediction_service = pred_svc
        logger.info("Initialized %s v%s (%s)", settings.app_name, settings.app_version, settings.app_env)
        yield

    app = FastAPI(
        title="ShiftGuard Research Platform API",
        version=settings.app_version,
        description=(
            "Explainable, reliability-aware cardiac prediction and evidence-grounded clinical research platform. "
            "Academic research prototype only; NOT clinically validated for diagnosis or emergency triage."
        ),
        lifespan=lifespan,
    )

    # Override get_settings when explicit test Settings provided
    if settings_override is not None:
        app.dependency_overrides[get_settings] = lambda: settings_override

    app.add_middleware(
        SafeguardMiddleware,
        max_request_bytes=settings.max_request_bytes,
        rate_limit_per_minute=settings.rate_limit_per_minute,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    register_exception_handlers(app)

    app.include_router(system.router)
    app.include_router(models.router)
    app.include_router(prediction.router)
    app.include_router(rag.router)
    app.include_router(ami_panic.router)
    return app


app = create_app()
