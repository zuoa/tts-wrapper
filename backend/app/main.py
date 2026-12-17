from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings
from app.routers import health, models, speech, voices
from app.services.asr import create_asr_transcriber
from app.services.model_manager import ModelManager
from app.services.tts_engine import create_tts_engine
from app.services.voice_store import VoiceStore

logger = logging.getLogger(__name__)


def _resolve_static_dir(settings: Settings) -> Path | None:
    project_root = Path(__file__).resolve().parents[2]
    candidates = [
        settings.tts_static_dir,
        Path("/app/static"),
        project_root / "static",
        project_root / "frontend" / "dist",
    ]
    for c in candidates:
        if not c:
            continue
        try:
            if c.exists() and (c / "index.html").exists():
                return c
        except OSError:
            continue
    return None


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    logging.basicConfig(
        level=getattr(logging, cfg.tts_log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    cfg.ensure_dirs()

    engine = create_tts_engine(cfg)
    model_manager = ModelManager(cfg, engine)
    voice_store = VoiceStore(cfg.db_path, cfg.voices_dir)
    asr = create_asr_transcriber(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Optional auto-download & auto-load default model on boot
        default_model = cfg.tts_default_model
        if cfg.tts_auto_download and not model_manager.is_downloaded(default_model):
            logger.info("Auto-downloading default model: %s", default_model)
            model_manager.start_download(
                repo_id=default_model,
                source="custom",
                custom_endpoint=cfg.hf_endpoint,
                auto_load=cfg.tts_auto_load,
            )
        elif cfg.tts_auto_load and model_manager.is_downloaded(default_model):
            try:
                logger.info("Auto-loading default model: %s", default_model)
                model_manager.load_model(default_model)
            except Exception as exc:
                logger.warning("Auto-load failed for %s: %s", default_model, exc)
        yield
        engine.unload_model()

    app = FastAPI(
        title="Qwen3-TTS Voice Cloning Server",
        description=(
            "Open-source Qwen3-TTS voice cloning & text-to-speech service with "
            "OpenAI-compatible API, Hugging Face / China mirror model management, and Jetson Orin support."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.engine = engine
    app.state.model_manager = model_manager
    app.state.voice_store = voice_store
    app.state.asr = asr

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Request-Id",
            "X-Audio-Duration",
            "X-Generation-Time",
            "X-RTF",
            "X-Sample-Rate",
            "X-Voice-Id",
            "X-Model-Id",
            "X-Enhancer-Backend",
        ],
    )

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        req_id = request.headers.get("X-Request-Id") or f"req_{uuid.uuid4().hex[:12]}"
        response = await call_next(request)
        response.headers["X-Request-Id"] = req_id
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        if isinstance(exc.detail, dict) and "error" in exc.detail:
            return JSONResponse(status_code=exc.status_code, content=exc.detail, headers=exc.headers)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"message": str(exc.detail), "type": "api_error"}},
            headers=exc.headers,
        )

    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(voices.router)
    app.include_router(speech.router)

    # Serve compiled React SPA if available
    static_dir = _resolve_static_dir(cfg)
    if static_dir is not None:
        assets_dir = static_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        async def serve_root():
            return FileResponse(static_dir / "index.html")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            # Do not hijack API / docs paths
            if full_path.startswith(("v1/", "docs", "redoc", "openapi.json", "healthz", "readyz")):
                raise HTTPException(status_code=404, detail="Not Found")
            candidate = static_dir / full_path
            if candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(static_dir / "index.html")

    return app


app = create_app()
