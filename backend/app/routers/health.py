from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status

from app.auth import verify_api_key
from app.config import SUPPORTED_LANGUAGES
from app.schemas import SystemInfoResponse
from app.services.audio_processor import is_ffmpeg_available
from app.services.tts_engine import get_hardware_info

router = APIRouter(tags=["System"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request, response: Response) -> dict[str, str | bool | None]:
    """Readiness probe: returns 200 when a TTS model is loaded, 503 otherwise."""
    engine = request.app.state.engine
    ready = engine.is_loaded
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "ready": ready,
        "active_model": engine.active_model_id,
    }


@router.get("/v1/system/info", response_model=SystemInfoResponse, dependencies=[Depends(verify_api_key)])
async def system_info(request: Request) -> SystemInfoResponse:
    settings = request.app.state.settings
    engine = request.app.state.engine
    model_manager = request.app.state.model_manager
    voice_store = request.app.state.voice_store
    asr = request.app.state.asr

    cuda_available, gpu_name = get_hardware_info()
    return SystemInfoResponse(
        version="0.1.0",
        engine=engine.engine_name,
        device=engine.device_label,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        active_model=engine.active_model_id,
        model_loaded=engine.is_loaded,
        default_model=settings.tts_default_model,
        hf_endpoint=model_manager.hf_endpoint,
        asr_backend=asr.name,
        auth_enabled=bool(settings.api_key_list),
        ffmpeg_available=is_ffmpeg_available(),
        supported_languages=SUPPORTED_LANGUAGES,
        supports_instruct=engine.supports_instruct,
        supported_inline_tags=list(engine.supported_inline_tags),
        supported_engines=list(engine.supported_engine_types),
        min_audio_seconds=settings.tts_min_audio_seconds,
        max_audio_seconds=settings.tts_max_audio_seconds,
        target_clip_seconds=settings.tts_target_clip_seconds,
        voices_count=voice_store.count(),
    )
