from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


AudioFormat = Literal["wav", "mp3", "flac", "ogg", "opus", "aac", "pcm"]


class ErrorDetail(BaseModel):
    message: str
    type: str = "invalid_request_error"
    code: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


# ---------- Speech / TTS ----------

class OpenAISpeechRequest(BaseModel):
    """OpenAI-compatible /v1/audio/speech payload with optional Qwen3-TTS extensions."""

    model: str = Field(
        default="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        description="Model repo ID or alias (e.g. 'Qwen/Qwen3-TTS-12Hz-0.6B-Base', 'tts-1').",
    )
    input: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text to synthesize into speech.",
    )
    voice: str = Field(
        ...,
        min_length=1,
        description="Voice ID or voice name created via /v1/voices.",
    )
    response_format: AudioFormat = Field(
        default="wav",
        description="Output audio format: wav, mp3, flac, ogg, opus, aac, pcm.",
    )
    speed: float = Field(
        default=1.0,
        ge=0.5,
        le=2.0,
        description="Playback speed multiplier (0.5 to 2.0).",
    )
    language: str = Field(
        default="Auto",
        description="Target language (Auto, Chinese, English, Japanese, Korean, etc.).",
    )
    instructions: str | None = Field(
        default=None,
        max_length=500,
        description="Optional natural language speaking style / emotion instruction (OpenAI-compatible; supported by CosyVoice 2/3).",
    )
    instruct: str | None = Field(
        default=None,
        max_length=500,
        description="Alias for instructions.",
    )


class SynthesizeRequest(BaseModel):
    """Extended native synthesis payload."""

    text: str = Field(..., min_length=1, max_length=5000)
    voice_id: str = Field(..., min_length=1)
    language: str = Field(default="Auto")
    response_format: AudioFormat = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    model: str | None = Field(default=None)
    instruct: str | None = Field(default=None, max_length=500)


# ---------- Voices ----------

class VoiceInfo(BaseModel):
    id: str
    name: str
    description: str = ""
    language: str = "Auto"
    ref_text: str = ""
    clone_mode: Literal["icl", "x_vector"] = "x_vector"
    original_duration: float
    clip_duration: float
    clip_start: float
    clip_end: float
    sample_rate: int = 24000
    created_at: datetime
    updated_at: datetime
    sample_url: str
    original_url: str


class VoiceListResponse(BaseModel):
    object: str = "list"
    data: list[VoiceInfo]
    total: int


class VoiceUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=500)
    language: str | None = None
    ref_text: str | None = Field(default=None, max_length=2000)
    clip_start: float | None = Field(default=None, ge=0.0)
    clip_end: float | None = Field(default=None, gt=0.0)


# ---------- Models ----------

class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    name: str
    size: str = ""
    description: str = ""
    engine: str = "qwen3"
    recommended: bool = False
    downloaded: bool = False
    loaded: bool = False
    local_path: str | None = None
    disk_size_mb: float | None = None


class ModelListResponse(BaseModel):
    object: str = "list"
    data: list[ModelInfo]
    active_model: str | None = None
    default_model: str
    hf_endpoint: str
    mirrors: dict[str, str]


class ModelDownloadRequest(BaseModel):
    repo_id: str = Field(
        default="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        min_length=3,
        max_length=200,
        description="Hugging Face repository ID, e.g. Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    )
    source: Literal["mirror", "official", "custom"] = Field(
        default="mirror",
        description="mirror (hf-mirror.com), official (huggingface.co), or custom endpoint.",
    )
    endpoint: str | None = Field(
        default=None,
        description="Custom Hugging Face endpoint URL when source='custom'.",
    )
    hf_token: str | None = Field(
        default=None,
        description="Optional Hugging Face access token for gated/private repos.",
    )
    auto_load: bool = Field(
        default=True,
        description="Automatically load the model into memory after download completes.",
    )


class ModelLoadRequest(BaseModel):
    repo_id: str = Field(..., min_length=3, max_length=200)


class DownloadTaskInfo(BaseModel):
    task_id: str
    repo_id: str
    endpoint: str
    status: Literal["pending", "downloading", "loading", "completed", "failed"]
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    downloaded_bytes: int = 0
    total_bytes: int = 0
    current_file: str = ""
    message: str = ""
    error: str | None = None
    local_path: str | None = None
    created_at: datetime
    updated_at: datetime


# ---------- System ----------

class SystemInfoResponse(BaseModel):
    version: str
    engine: str
    device: str
    cuda_available: bool
    gpu_name: str | None = None
    active_model: str | None = None
    model_loaded: bool = False
    default_model: str
    hf_endpoint: str
    asr_backend: str
    auth_enabled: bool
    ffmpeg_available: bool
    supported_languages: list[str]
    supports_instruct: bool = False
    supported_inline_tags: list[str] = Field(default_factory=list)
    supported_engines: list[str] = Field(default_factory=list)
    min_audio_seconds: float
    max_audio_seconds: float
    target_clip_seconds: float
    voices_count: int
