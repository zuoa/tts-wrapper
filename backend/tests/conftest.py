from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def make_wav_bytes(
    duration_sec: float = 5.0,
    sr: int = 24000,
    freq: float = 440.0,
    silence_prefix: float = 0.0,
    silence_suffix: float = 0.0,
) -> bytes:
    """Create a synthetic WAV file with configurable leading/trailing silence."""
    parts = []
    if silence_prefix > 0:
        parts.append(np.zeros(int(sr * silence_prefix), dtype=np.float32))
    speech_dur = max(0.5, duration_sec - silence_prefix - silence_suffix)
    t = np.linspace(0.0, speech_dur, int(sr * speech_dur), endpoint=False, dtype=np.float32)
    # Modulated tone to mimic speech syllables
    envelope = 0.6 + 0.4 * np.sin(2.0 * np.pi * 3.5 * t)
    signal = (0.5 * np.sin(2.0 * np.pi * freq * t) * envelope).astype(np.float32)
    parts.append(signal)
    if silence_suffix > 0:
        parts.append(np.zeros(int(sr * silence_suffix), dtype=np.float32))

    audio = np.concatenate(parts)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> Settings:
    return Settings(
        TTS_DATA_DIR=tmp_path / "data",
        TTS_ENGINE="mock",
        TTS_DEFAULT_MODEL="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        HF_ENDPOINT="https://hf-mirror.com",
        TTS_API_KEYS="",
    )


@pytest.fixture()
def client(tmp_settings: Settings):
    app = create_app(tmp_settings)
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def authed_client(tmp_path: Path):
    cfg = Settings(
        TTS_DATA_DIR=tmp_path / "data_auth",
        TTS_ENGINE="mock",
        TTS_API_KEYS="secret-test-key-123",
    )
    app = create_app(cfg)
    with TestClient(app) as c:
        yield c
