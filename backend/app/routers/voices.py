from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Literal

import anyio
import soundfile as sf
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse

from app.auth import verify_api_key
from app.schemas import VoiceInfo, VoiceListResponse, VoiceUpdateRequest
from app.services.audio_enhancer import enhance_reference_audio
from app.services.audio_processor import AudioProcessingError, process_uploaded_voice

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/voices", tags=["Voices"], dependencies=[Depends(verify_api_key)])


@router.get("", response_model=VoiceListResponse)
async def list_voices(request: Request) -> VoiceListResponse:
    voice_store = request.app.state.voice_store
    records = voice_store.list_all()
    items = [r.to_schema() for r in records]
    return VoiceListResponse(data=items, total=len(items))


@router.post("", response_model=VoiceInfo, status_code=status.HTTP_201_CREATED)
async def create_voice(
    request: Request,
    file: UploadFile = File(..., description="Reference voice audio file (3s - 65s, e.g. 1-minute sample)."),
    name: str = Form(..., min_length=1, max_length=80, description="Display name for the cloned voice."),
    description: str = Form(default="", max_length=500),
    language: str = Form(default="Auto"),
    ref_text: str = Form(
        default="",
        max_length=2000,
        description="Optional transcript of the reference clip. Leave empty to use x-vector mode or auto-ASR.",
    ),
    auto_clip: bool = Form(
        default=True,
        description="Automatically select the cleanest 10-15s segment when uploaded audio is longer.",
    ),
    target_clip_seconds: float | None = Form(
        default=None,
        ge=3.0,
        le=30.0,
        description="Target clip duration in seconds for smart extraction (default 12s).",
    ),
    clip_start: float | None = Form(default=None, ge=0.0),
    clip_end: float | None = Form(default=None, gt=0.0),
    auto_transcribe: bool = Form(
        default=False,
        description="Use configured ASR backend to transcribe reference clip when ref_text is empty.",
    ),
    denoise: bool = Form(
        default=False,
        description="Apply AI vocal enhancement (ClearVoice MossFormer2_SE_48K / ffmpeg fallback) to clean background noise.",
    ),
) -> VoiceInfo:
    settings = request.app.state.settings
    voice_store = request.app.state.voice_store
    asr = request.app.state.asr

    raw_bytes = await file.read()
    max_bytes = settings.tts_max_upload_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "error": {
                    "message": f"Uploaded file exceeds maximum size of {settings.tts_max_upload_mb} MB.",
                    "type": "invalid_request_error",
                    "code": "file_too_large",
                }
            },
        )

    clip_len = target_clip_seconds or settings.tts_target_clip_seconds
    try:
        processed = await anyio.to_thread.run_sync(
            lambda: process_uploaded_voice(
                raw_bytes,
                file.filename or "upload.wav",
                min_seconds=settings.tts_min_audio_seconds,
                max_seconds=settings.tts_max_audio_seconds,
                target_clip_seconds=clip_len,
                auto_clip=auto_clip,
                clip_start=clip_start,
                clip_end=clip_end,
            )
        )
    except AudioProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": {"message": str(exc), "type": "invalid_request_error", "code": "invalid_audio"}},
        ) from exc

    clip_audio = processed.clip_audio
    clip_sr = processed.sample_rate
    if denoise:
        model_manager = request.app.state.model_manager
        clip_audio, clip_sr, _enhancer = await anyio.to_thread.run_sync(
            lambda: enhance_reference_audio(
                clip_audio,
                clip_sr,
                models_dir=settings.models_dir,
                hf_endpoint=model_manager.hf_endpoint,
                hf_token=settings.hf_token,
            )
        )

    final_ref_text = ref_text.strip()
    if not final_ref_text and auto_transcribe and asr.name != "none":
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                sf.write(tmp.name, clip_audio, clip_sr, subtype="PCM_16")
                transcribed = await anyio.to_thread.run_sync(asr.transcribe, Path(tmp.name), language)
                if transcribed:
                    final_ref_text = transcribed
        except Exception as exc:
            logger.warning("Optional ASR transcription failed (falling back to x-vector mode): %s", exc)

    record = voice_store.create(
        name=name,
        description=description,
        language=language,
        ref_text=final_ref_text,
        original_audio=processed.original_audio,
        clip_audio=clip_audio,
        sample_rate=clip_sr,
        original_duration=processed.original_duration,
        clip_duration=round(len(clip_audio) / clip_sr, 3),
        clip_start=processed.clip_start,
        clip_end=processed.clip_end,
    )
    return record.to_schema()


@router.get("/{voice_id}", response_model=VoiceInfo)
async def get_voice(voice_id: str, request: Request) -> VoiceInfo:
    voice_store = request.app.state.voice_store
    record = voice_store.get(voice_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"message": f"Voice '{voice_id}' not found.", "type": "not_found_error"}},
        )
    return record.to_schema()


@router.patch("/{voice_id}", response_model=VoiceInfo)
async def update_voice(voice_id: str, body: VoiceUpdateRequest, request: Request) -> VoiceInfo:
    settings = request.app.state.settings
    voice_store = request.app.state.voice_store
    engine = request.app.state.engine

    existing = voice_store.get(voice_id)
    if existing is None or existing.id != voice_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"message": f"Voice '{voice_id}' not found.", "type": "not_found_error"}},
        )

    clip_audio = None
    clip_start = None
    clip_end = None
    clip_duration = None

    if body.clip_start is not None or body.clip_end is not None:
        start = body.clip_start if body.clip_start is not None else existing.clip_start
        end = body.clip_end if body.clip_end is not None else existing.clip_end
        if end > existing.original_duration:
            end = existing.original_duration
        if end - start < settings.tts_min_audio_seconds:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": {
                        "message": f"Clip length must be at least {settings.tts_min_audio_seconds:.1f}s.",
                        "type": "invalid_request_error",
                    }
                },
            )
        orig_audio, sr = sf.read(str(existing.original_path), dtype="float32")
        clip_audio = orig_audio[int(start * sr) : int(end * sr)]
        clip_start = round(start, 3)
        clip_end = round(end, 3)
        clip_duration = round(len(clip_audio) / sr, 3)

    updated = voice_store.update(
        voice_id,
        name=body.name,
        description=body.description,
        language=body.language,
        ref_text=body.ref_text,
        clip_audio=clip_audio,
        clip_start=clip_start,
        clip_end=clip_end,
        clip_duration=clip_duration,
    )
    engine.invalidate_voice_cache(voice_id)
    assert updated is not None
    return updated.to_schema()


@router.post("/{voice_id}/enhance", response_model=VoiceInfo)
async def enhance_voice(voice_id: str, request: Request, response: Response) -> VoiceInfo:
    """Re-extract the reference clip from original audio and run AI speech enhancement."""
    settings = request.app.state.settings
    voice_store = request.app.state.voice_store
    model_manager = request.app.state.model_manager
    engine = request.app.state.engine

    existing = voice_store.get(voice_id)
    if existing is None or existing.id != voice_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"message": f"Voice '{voice_id}' not found.", "type": "not_found_error"}},
        )

    # Start from original_path segment when available so repeated enhance calls stay clean
    if existing.original_path.exists():
        orig_audio, sr = sf.read(str(existing.original_path), dtype="float32", always_2d=False)
        start_idx = max(0, int(existing.clip_start * sr))
        end_idx = min(len(orig_audio), int(existing.clip_end * sr))
        source_clip = orig_audio[start_idx:end_idx] if end_idx > start_idx else orig_audio
    elif existing.clip_path.exists():
        source_clip, sr = sf.read(str(existing.clip_path), dtype="float32", always_2d=False)
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"message": "Audio file not found on disk.", "type": "not_found_error"}},
        )

    enhanced_clip, out_sr, backend_used = await anyio.to_thread.run_sync(
        lambda: enhance_reference_audio(
            source_clip,
            int(sr),
            models_dir=settings.models_dir,
            hf_endpoint=model_manager.hf_endpoint,
            hf_token=settings.hf_token,
        )
    )
    updated = voice_store.update(
        voice_id,
        clip_audio=enhanced_clip,
        clip_duration=round(len(enhanced_clip) / out_sr, 3),
    )
    engine.invalidate_voice_cache(voice_id)
    response.headers["X-Enhancer-Backend"] = backend_used
    assert updated is not None
    return updated.to_schema()


@router.delete("/{voice_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_voice(voice_id: str, request: Request) -> None:
    voice_store = request.app.state.voice_store
    engine = request.app.state.engine
    deleted = voice_store.delete(voice_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"message": f"Voice '{voice_id}' not found.", "type": "not_found_error"}},
        )
    engine.invalidate_voice_cache(voice_id)


@router.get("/{voice_id}/sample")
async def get_voice_sample(
    voice_id: str,
    request: Request,
    kind: Literal["clip", "original"] = Query(default="clip"),
) -> FileResponse:
    voice_store = request.app.state.voice_store
    record = voice_store.get(voice_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"message": f"Voice '{voice_id}' not found.", "type": "not_found_error"}},
        )
    target = record.clip_path if kind == "clip" else record.original_path
    if not target.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"message": "Audio sample file not found on disk.", "type": "not_found_error"}},
        )
    return FileResponse(
        path=target,
        media_type="audio/wav",
        filename=f"{record.id}_{kind}.wav",
    )
