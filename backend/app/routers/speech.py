from __future__ import annotations

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.auth import verify_api_key
from app.schemas import OpenAISpeechRequest, SynthesizeRequest
from app.services.audio_processor import AudioProcessingError, encode_audio
from app.services.tts_engine import EngineNotReadyError

router = APIRouter(tags=["Speech Synthesis"], dependencies=[Depends(verify_api_key)])


async def _run_synthesis(
    request: Request,
    *,
    text: str,
    voice_ref: str,
    language: str,
    response_format: str,
    speed: float,
    requested_model: str | None = None,
    instruct: str | None = None,
) -> Response:
    voice_store = request.app.state.voice_store
    engine = request.app.state.engine
    model_manager = request.app.state.model_manager

    voice = voice_store.get(voice_ref)
    if voice is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error": {
                    "message": f"Voice '{voice_ref}' not found. Create a voice first via POST /v1/voices.",
                    "type": "invalid_request_error",
                    "code": "voice_not_found",
                }
            },
        )

    # Auto-load default or requested downloaded model if nothing is loaded yet
    if not engine.is_loaded:
        candidate = (
            requested_model
            if requested_model and model_manager.is_downloaded(requested_model)
            else request.app.state.settings.tts_default_model
        )
        if model_manager.is_downloaded(candidate):
            await anyio.to_thread.run_sync(model_manager.load_model, candidate)

    effective_lang = language if language and language != "Auto" else (voice.language or "Auto")

    try:
        result = await anyio.to_thread.run_sync(
            lambda: engine.synthesize(
                text=text,
                voice=voice,
                language=effective_lang,
                speed=speed,
                instruct=instruct,
            )
        )
        audio_bytes, media_type = await anyio.to_thread.run_sync(
            encode_audio,
            result.audio,
            result.sample_rate,
            response_format,
        )
    except EngineNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": {
                    "message": str(exc),
                    "type": "service_unavailable",
                    "code": "model_not_loaded",
                }
            },
        ) from exc
    except AudioProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "audio_encoding_failed",
                }
            },
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": {
                    "message": f"TTS synthesis failed: {exc}",
                    "type": "server_error",
                    "code": "synthesis_error",
                }
            },
        ) from exc

    ext = response_format.lower()
    headers = {
        "Content-Disposition": f'inline; filename="speech.{ext}"',
        "X-Audio-Duration": f"{result.audio_duration:.3f}",
        "X-Generation-Time": f"{result.generation_seconds:.4f}",
        "X-RTF": f"{result.rtf:.3f}",
        "X-Sample-Rate": str(result.sample_rate),
        "X-Voice-Id": voice.id,
        "X-Model-Id": engine.active_model_id or "",
    }
    return Response(content=audio_bytes, media_type=media_type, headers=headers)


@router.post(
    "/v1/audio/speech",
    summary="OpenAI-compatible Text-to-Speech synthesis",
    responses={200: {"content": {"audio/wav": {}, "audio/mpeg": {}, "audio/flac": {}}}},
)
async def openai_audio_speech(body: OpenAISpeechRequest, request: Request) -> Response:
    """Drop-in compatible with OpenAI `POST /v1/audio/speech`.

    Pass any created `voice_id` or `voice.name` as `voice`.
    """
    effective_instruct = body.instructions if body.instructions is not None else body.instruct
    return await _run_synthesis(
        request,
        text=body.input,
        voice_ref=body.voice,
        language=body.language,
        response_format=body.response_format,
        speed=body.speed,
        requested_model=body.model,
        instruct=effective_instruct,
    )


@router.post(
    "/v1/tts/synthesize",
    summary="Native Qwen3-TTS / CosyVoice synthesis endpoint",
    responses={200: {"content": {"audio/wav": {}, "audio/mpeg": {}, "audio/flac": {}}}},
)
async def synthesize_speech(body: SynthesizeRequest, request: Request) -> Response:
    """Native synthesis endpoint with explicit voice_id, language, and optional instruct options."""
    return await _run_synthesis(
        request,
        text=body.text,
        voice_ref=body.voice_id,
        language=body.language,
        response_format=body.response_format,
        speed=body.speed,
        requested_model=body.model,
        instruct=body.instruct,
    )
