from __future__ import annotations

import numpy as np
import pytest

from app.services.audio_processor import (
    AudioProcessingError,
    TARGET_SAMPLE_RATE,
    encode_audio,
    extract_best_segment,
    process_uploaded_voice,
)
from tests.conftest import make_wav_bytes


def test_smart_clip_extracts_active_speech_from_one_minute_audio():
    """Given a 60s audio with 20s silence -> 15s clear speech -> 25s silence,
    extract_best_segment should land squarely inside the active speech region."""
    sr = TARGET_SAMPLE_RATE
    silence_start = np.zeros(int(20 * sr), dtype=np.float32)
    t = np.linspace(0, 15, int(15 * sr), endpoint=False, dtype=np.float32)
    speech = (0.5 * np.sin(2 * np.pi * 300 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(
        np.float32
    )
    silence_end = np.zeros(int(25 * sr), dtype=np.float32)
    full = np.concatenate([silence_start, speech, silence_end])

    clip, start_sec, end_sec = extract_best_segment(full, sr, target_seconds=12.0)
    assert abs((end_sec - start_sec) - 12.0) < 0.1
    assert start_sec >= 18.0
    assert end_sec <= 37.0
    assert len(clip) == int(12.0 * sr)


def test_process_uploaded_voice_rejects_too_short_and_too_long():
    short_wav = make_wav_bytes(duration_sec=1.2)
    with pytest.raises(AudioProcessingError, match="too short"):
        process_uploaded_voice(short_wav, "short.wav", min_seconds=3.0, max_seconds=65.0)

    long_wav = make_wav_bytes(duration_sec=70.0)
    with pytest.raises(AudioProcessingError, match="exceeds maximum"):
        process_uploaded_voice(long_wav, "long.wav", min_seconds=3.0, max_seconds=65.0)


def test_process_uploaded_voice_60s_auto_clips_to_12s():
    one_min = make_wav_bytes(duration_sec=60.0, silence_prefix=10.0, silence_suffix=15.0)
    result = process_uploaded_voice(
        one_min,
        "sample_1min.wav",
        min_seconds=3.0,
        max_seconds=65.0,
        target_clip_seconds=12.0,
        auto_clip=True,
    )
    assert result.sample_rate == TARGET_SAMPLE_RATE
    assert 59.5 <= result.original_duration <= 60.5
    assert 11.5 <= result.clip_duration <= 12.5
    assert result.clip_start >= 8.0


def test_encode_native_formats():
    sr = TARGET_SAMPLE_RATE
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    audio = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    for fmt, expected_ct in [
        ("wav", "audio/wav"),
        ("flac", "audio/flac"),
        ("ogg", "audio/ogg"),
        ("pcm", "audio/pcm"),
    ]:
        data, media_type = encode_audio(audio, sr, fmt)
        assert media_type == expected_ct
        assert len(data) > 100
