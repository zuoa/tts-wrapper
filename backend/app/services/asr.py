from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


class ASRTranscriber(Protocol):
    """Pluggable ASR interface for optional reference audio transcription."""

    @property
    def name(self) -> str: ...

    def transcribe(self, audio_path: Path, language: str | None = None) -> str | None: ...


class NoOpASRTranscriber:
    @property
    def name(self) -> str:
        return "none"

    def transcribe(self, audio_path: Path, language: str | None = None) -> str | None:
        return None


class FasterWhisperASRTranscriber:
    """Optional local faster-whisper backend (lazy-loaded to conserve Jetson memory)."""

    def __init__(self, model_size: str = "small", device: str = "auto") -> None:
        self._model_size = model_size
        self._device = device
        self._model = None

    @property
    def name(self) -> str:
        return f"faster_whisper:{self._model_size}"

    def _get_model(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "faster-whisper is not installed. Install it via `pip install faster-whisper`."
                ) from exc
            compute_type = "int8" if self._device == "cpu" else "float16"
            device = "cuda" if self._device.startswith("cuda") else "cpu"
            self._model = WhisperModel(self._model_size, device=device, compute_type=compute_type)
        return self._model

    def transcribe(self, audio_path: Path, language: str | None = None) -> str | None:
        model = self._get_model()
        lang_map = {
            "Chinese": "zh",
            "English": "en",
            "Japanese": "ja",
            "Korean": "ko",
            "German": "de",
            "French": "fr",
            "Russian": "ru",
            "Portuguese": "pt",
            "Spanish": "es",
            "Italian": "it",
        }
        lang_code = lang_map.get(language or "", None)
        segments, _ = model.transcribe(str(audio_path), language=lang_code, vad_filter=True)
        text = "".join(seg.text for seg in segments).strip()
        return text or None


class OpenAIAPIASRTranscriber:
    """Calls any external OpenAI-compatible /v1/audio/transcriptions service."""

    def __init__(self, base_url: str, api_key: str, model: str = "whisper-1") -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model

    @property
    def name(self) -> str:
        return f"openai_api:{self._model}"

    def transcribe(self, audio_path: Path, language: str | None = None) -> str | None:
        if not self._base_url:
            return None
        url = f"{self._base_url}/v1/audio/transcriptions"
        headers = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        with audio_path.open("rb") as f:
            files = {"file": (audio_path.name, f, "audio/wav")}
            data = {"model": self._model}
            resp = httpx.post(url, headers=headers, files=files, data=data, timeout=60.0)
            resp.raise_for_status()
            payload = resp.json()
            text = (payload.get("text") or "").strip()
            return text or None


def create_asr_transcriber(settings: Settings) -> ASRTranscriber:
    backend = settings.tts_asr_backend
    if backend == "faster_whisper":
        logger.info("Configured ASR backend: faster_whisper (%s)", settings.tts_asr_whisper_model)
        return FasterWhisperASRTranscriber(
            model_size=settings.tts_asr_whisper_model,
            device=settings.tts_device,
        )
    if backend == "openai_api":
        logger.info("Configured ASR backend: openai_api (%s)", settings.tts_asr_openai_base_url)
        return OpenAIAPIASRTranscriber(
            base_url=settings.tts_asr_openai_base_url,
            api_key=settings.tts_asr_openai_api_key,
            model=settings.tts_asr_openai_model,
        )
    return NoOpASRTranscriber()
