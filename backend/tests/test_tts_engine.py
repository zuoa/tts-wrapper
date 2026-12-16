from __future__ import annotations

import builtins
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.config import Settings
from app.services.tts_engine import Qwen3TTSEngine
from app.services.voice_store import VoiceRecord


def _make_voice(tmp_path: Path, voice_id: str = "voice_test123", ref_text: str = "") -> VoiceRecord:
    now = datetime.now(timezone.utc)
    voice_dir = tmp_path / "voices" / voice_id
    voice_dir.mkdir(parents=True, exist_ok=True)
    clip = voice_dir / "clip.wav"
    orig = voice_dir / "original.wav"
    clip.write_bytes(b"RIFF")
    orig.write_bytes(b"RIFF")
    return VoiceRecord(
        id=voice_id,
        name="Test Voice",
        description="",
        language="Chinese",
        ref_text=ref_text,
        original_path=orig,
        clip_path=clip,
        original_duration=10.0,
        clip_duration=10.0,
        clip_start=0.0,
        clip_end=10.0,
        sample_rate=24000,
        created_at=now,
        updated_at=now,
    )


def _install_fake_torch(monkeypatch, cuda_available: bool = True, version: str = "2.5.1"):
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = version
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.float32 = "float32"

    class _Cuda:
        @staticmethod
        def is_available():
            return cuda_available

        @staticmethod
        def is_bf16_supported():
            return True

        @staticmethod
        def empty_cache():
            pass

    fake_torch.cuda = _Cuda
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def _install_fake_standard_qwen(monkeypatch):
    calls: dict[str, list] = {"load": [], "prompt": [], "synth": []}

    class FakeQwen3TTSModel:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            calls["load"].append((source, kwargs))
            return cls()

        def create_voice_clone_prompt(self, *, ref_audio, ref_text, x_vector_only_mode):
            calls["prompt"].append((ref_audio, ref_text, x_vector_only_mode))
            return {"prompt_for": ref_audio, "xvec": x_vector_only_mode}

        def generate_voice_clone(self, *, text, language, voice_clone_prompt):
            calls["synth"].append((text, language, voice_clone_prompt))
            return [np.ones(2400, dtype=np.float32) * 0.25], 24000

    mod = types.ModuleType("qwen_tts")
    mod.Qwen3TTSModel = FakeQwen3TTSModel
    monkeypatch.setitem(sys.modules, "qwen_tts", mod)
    return calls


def test_faster_qwen3_primary_and_cache_invalidation(monkeypatch, tmp_path: Path):
    _install_fake_torch(monkeypatch, cuda_available=True)
    std_calls = _install_fake_standard_qwen(monkeypatch)
    faster_calls: dict[str, list] = {"load": [], "synth": []}

    class FakeFasterQwen3TTS:
        def __init__(self):
            self._voice_prompt_cache = {}

        @classmethod
        def from_pretrained(cls, source, **kwargs):
            faster_calls["load"].append((source, kwargs))
            return cls()

        def generate_voice_clone(self, *, text, language, ref_audio, ref_text, xvec_only):
            faster_calls["synth"].append((text, language, ref_audio, ref_text, xvec_only))
            self._voice_prompt_cache[(ref_audio, ref_text, xvec_only, True)] = ("vcp", [None])
            return [np.ones(4800, dtype=np.float32) * 0.1], 24000

    faster_mod = types.ModuleType("faster_qwen3_tts")
    faster_mod.FasterQwen3TTS = FakeFasterQwen3TTS
    monkeypatch.setitem(sys.modules, "faster_qwen3_tts", faster_mod)

    settings = Settings(TTS_DATA_DIR=tmp_path / "data", TTS_ENGINE="qwen3", TTS_USE_FASTER_ENGINE=True)
    engine = Qwen3TTSEngine(settings)
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    engine.load_model("Qwen/Qwen3-TTS-12Hz-0.6B-Base", model_dir)
    assert engine.engine_name == "faster-qwen3"
    assert len(faster_calls["load"]) == 1
    assert len(std_calls["load"]) == 0

    voice = _make_voice(tmp_path, voice_id="voice_abc", ref_text="")
    res = engine.synthesize(text="你好", voice=voice, language="Chinese")
    assert res.sample_rate == 24000
    assert res.audio_duration == 0.2
    assert faster_calls["synth"][0][4] is True  # xvec_only=True when ref_text is empty

    assert len(engine._model._voice_prompt_cache) == 1
    engine.invalidate_voice_cache("voice_abc")
    assert len(engine._model._voice_prompt_cache) == 0


def test_fallback_to_standard_when_faster_missing_or_load_fails(monkeypatch, tmp_path: Path):
    _install_fake_torch(monkeypatch, cuda_available=True)
    std_calls = _install_fake_standard_qwen(monkeypatch)

    real_import = builtins.__import__

    def _block_faster(name, *args, **kwargs):
        if name == "faster_qwen3_tts":
            raise ImportError("No module named 'faster_qwen3_tts'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "faster_qwen3_tts", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_faster)

    settings = Settings(TTS_DATA_DIR=tmp_path / "data", TTS_ENGINE="qwen3", TTS_USE_FASTER_ENGINE=True)
    engine = Qwen3TTSEngine(settings)
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    engine.load_model("Qwen/Qwen3-TTS-12Hz-0.6B-Base", model_dir)
    assert engine.engine_name == "qwen3"
    assert len(std_calls["load"]) == 1

    voice = _make_voice(tmp_path, ref_text="参考文本")
    res = engine.synthesize(text="测试回退", voice=voice, language="Chinese")
    assert res.audio_duration == 0.1
    assert std_calls["prompt"][0][2] is False  # ICL mode


def test_runtime_fallback_when_faster_capture_fails(monkeypatch, tmp_path: Path):
    _install_fake_torch(monkeypatch, cuda_available=True)
    std_calls = _install_fake_standard_qwen(monkeypatch)

    class FailingFasterQwen3TTS:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            return cls()

        def generate_voice_clone(self, **kwargs):
            raise RuntimeError("CUDA graph capture failed")

    faster_mod = types.ModuleType("faster_qwen3_tts")
    faster_mod.FasterQwen3TTS = FailingFasterQwen3TTS
    monkeypatch.setitem(sys.modules, "faster_qwen3_tts", faster_mod)

    settings = Settings(TTS_DATA_DIR=tmp_path / "data", TTS_ENGINE="qwen3", TTS_USE_FASTER_ENGINE=True)
    engine = Qwen3TTSEngine(settings)
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    engine.load_model("Qwen/Qwen3-TTS-12Hz-0.6B-Base", model_dir)
    assert engine.engine_name == "faster-qwen3"

    voice = _make_voice(tmp_path)
    res = engine.synthesize(text="捕获失败自动回退", voice=voice, language="Chinese")
    assert res.audio_duration == 0.1
    assert engine.engine_name == "qwen3"
    assert len(std_calls["load"]) == 1
    assert len(std_calls["synth"]) == 1
