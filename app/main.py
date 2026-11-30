"""FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager, AsyncExitStack, ExitStack
from pathlib import Path

from fastapi import FastAPI

from app.api.routes import calls, health
from app.core.config import settings
from app.services.gpu_diagnostics import configure_gpu
from app.services.gpu_telemetry import GPUSampler
from app.services.ollama_bootstrap import ensure_model_loaded
from app.services.tts import initialize_tts
from app.services.asterisk_ari import AsteriskARIController

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s – %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    configure_gpu(settings)
    application.state.tts_startup = await initialize_tts()
    if settings.llm_provider == "ollama":
        logger.info("Starting up – bootstrapping Ollama model …")
        await ensure_model_loaded()
    async with AsyncExitStack() as services:
        application.state.asterisk = None
        if settings.asterisk_enabled:
            controller = AsteriskARIController(settings)
            services.push_async_callback(controller.stop)
            application.state.asterisk = controller
            await controller.start()
        with ExitStack() as capture:
            if settings.gpu_telemetry_enabled:
                capture.enter_context(GPUSampler(
                    Path(settings.gpu_telemetry_output), settings.gpu_telemetry_interval_s,
                    settings.gpu_telemetry_max_samples,
                ))
            yield
    logger.info("Shutting down.")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Multilingual voice agent backend for harm-reduction telephony.",
    lifespan=lifespan,
)

app.include_router(health.router, tags=["health"])
app.include_router(calls.router, tags=["calls"])
