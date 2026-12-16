from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


SUPPORTED_LANGUAGES: list[str] = [
    "Auto",
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Russian",
    "Portuguese",
    "Spanish",
    "Italian",
]

PRESET_MODELS: list[dict[str, str]] = [
    {
        "repo_id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "name": "Qwen3-TTS 0.6B Base (推荐 / Jetson Orin 友好)",
        "size": "~1.8 GB",
        "description": "千问 3 TTS 0.6B 语音克隆基础模型，配合 faster-qwen3 CUDA Graphs 低显存高速推理。",
        "recommended": "true",
        "engine": "qwen3",
    },
    {
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "name": "Qwen3-TTS 1.7B Base (高保真 / 大内存设备)",
        "size": "~4.2 GB",
        "description": "千问 3 TTS 1.7B 语音克隆基础模型，更高韵律与音色相似度，建议 AGX Orin / 大显存 GPU 使用。",
        "recommended": "false",
        "engine": "qwen3",
    },
    {
        "repo_id": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
        "name": "CosyVoice 3 0.5B (推荐 / 支持笑声标签与情绪指令)",
        "size": "~2.1 GB",
        "description": "阿里通义最新 0.5B 语音克隆模型，原生支持 [laughter]/[breath]/[sigh] 内联标签与自然语言情绪指令。",
        "recommended": "true",
        "engine": "cosyvoice",
    },
    {
        "repo_id": "FunAudioLLM/CosyVoice2-0.5B",
        "name": "CosyVoice 2 0.5B (经典稳定 / 支持笑声与指令)",
        "size": "~2.0 GB",
        "description": "阿里通义 CosyVoice2 0.5B 模型，支持零样本声音克隆、方言/情绪指令及内联副语言控制标签。",
        "recommended": "false",
        "engine": "cosyvoice",
    },
]

COSYVOICE_INLINE_TAGS: list[str] = [
    "[laughter]",
    "[breath]",
    "[sigh]",
    "[cough]",
    "[quick_breath]",
    "[lipsmack]",
    "<laughter>...</laughter>",
    "<strong>...</strong>",
]

HF_MIRRORS: dict[str, str] = {
    "mirror": "https://hf-mirror.com",
    "official": "https://huggingface.co",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    tts_host: str = Field(default="0.0.0.0", alias="TTS_HOST")
    tts_port: int = Field(default=8000, alias="TTS_PORT")
    tts_log_level: str = Field(default="INFO", alias="TTS_LOG_LEVEL")
    tts_cors_origins: str = Field(default="*", alias="TTS_CORS_ORIGINS")

    # Auth (optional comma-separated Bearer API keys)
    tts_api_keys: str = Field(default="", alias="TTS_API_KEYS")

    # Hugging Face & Model
    hf_endpoint: str = Field(default="https://hf-mirror.com", alias="HF_ENDPOINT")
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")
    tts_default_model: str = Field(
        default="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        alias="TTS_DEFAULT_MODEL",
    )
    tts_engine: Literal["auto", "qwen3", "cosyvoice", "mock"] = Field(
        default="qwen3", alias="TTS_ENGINE"
    )
    tts_device: str = Field(default="auto", alias="TTS_DEVICE")
    tts_dtype: Literal["auto", "bfloat16", "float16", "float32"] = Field(
        default="auto", alias="TTS_DTYPE"
    )
    tts_attn_implementation: Literal["auto", "sdpa", "eager", "flash_attention_2"] = Field(
        default="auto", alias="TTS_ATTN_IMPLEMENTATION"
    )
    tts_use_faster_engine: bool = Field(default=True, alias="TTS_USE_FASTER_ENGINE")
    tts_faster_max_seq_len: int = Field(default=2048, ge=256, le=8192, alias="TTS_FASTER_MAX_SEQ_LEN")
    # CosyVoice 2 / 3 engine options
    tts_cosyvoice_repo_dir: Path | None = Field(default=None, alias="TTS_COSYVOICE_REPO_DIR")
    tts_cosyvoice_fp16: bool = Field(default=True, alias="TTS_COSYVOICE_FP16")
    tts_cosyvoice_load_trt: bool = Field(default=False, alias="TTS_COSYVOICE_LOAD_TRT")
    tts_cosyvoice_load_vllm: bool = Field(default=False, alias="TTS_COSYVOICE_LOAD_VLLM")
    tts_auto_download: bool = Field(default=False, alias="TTS_AUTO_DOWNLOAD")
    tts_auto_load: bool = Field(default=False, alias="TTS_AUTO_LOAD")

    # Storage paths
    tts_data_dir: Path = Field(default=Path("./data"), alias="TTS_DATA_DIR")
    tts_models_dir: Path | None = Field(default=None, alias="TTS_MODELS_DIR")
    tts_voices_dir: Path | None = Field(default=None, alias="TTS_VOICES_DIR")

    # Voice upload & smart clip settings
    tts_min_audio_seconds: float = Field(default=3.0, alias="TTS_MIN_AUDIO_SECONDS")
    tts_max_audio_seconds: float = Field(default=65.0, alias="TTS_MAX_AUDIO_SECONDS")
    tts_target_clip_seconds: float = Field(default=12.0, alias="TTS_TARGET_CLIP_SECONDS")
    tts_max_upload_mb: int = Field(default=50, alias="TTS_MAX_UPLOAD_MB")

    # Optional ASR auto-transcription
    tts_asr_backend: Literal["none", "faster_whisper", "openai_api"] = Field(
        default="none", alias="TTS_ASR_BACKEND"
    )
    tts_asr_whisper_model: str = Field(default="small", alias="TTS_ASR_WHISPER_MODEL")
    tts_asr_openai_base_url: str = Field(default="", alias="TTS_ASR_OPENAI_BASE_URL")
    tts_asr_openai_api_key: str = Field(default="", alias="TTS_ASR_OPENAI_API_KEY")
    tts_asr_openai_model: str = Field(default="whisper-1", alias="TTS_ASR_OPENAI_MODEL")

    # Static frontend path
    tts_static_dir: Path | None = Field(default=None, alias="TTS_STATIC_DIR")

    @property
    def models_dir(self) -> Path:
        return self.tts_models_dir or (self.tts_data_dir / "models")

    @property
    def voices_dir(self) -> Path:
        return self.tts_voices_dir or (self.tts_data_dir / "voices")

    @property
    def db_path(self) -> Path:
        return self.tts_data_dir / "voices.db"

    @property
    def api_key_list(self) -> list[str]:
        if not self.tts_api_keys.strip():
            return []
        return [k.strip() for k in self.tts_api_keys.split(",") if k.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        if self.tts_cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.tts_cors_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        self.tts_data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
