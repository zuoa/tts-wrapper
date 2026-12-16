from __future__ import annotations

import gc
import hashlib
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings
from app.services.audio_processor import TARGET_SAMPLE_RATE, apply_speed
from app.services.voice_store import VoiceRecord

logger = logging.getLogger(__name__)


class EngineNotReadyError(RuntimeError):
    """Raised when synthesis is requested before a model is loaded."""


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    generation_seconds: float
    audio_duration: float

    @property
    def rtf(self) -> float:
        if self.audio_duration <= 0:
            return 0.0
        return round(self.generation_seconds / self.audio_duration, 3)


def _detect_cuda() -> tuple[bool, str | None]:
    try:
        import torch

        if torch.cuda.is_available():
            try:
                name = torch.cuda.get_device_name(0)
            except Exception:
                name = "CUDA GPU"
            return True, name
    except Exception:
        pass
    return False, None


class BaseTTSEngine:
    """Abstract base for TTS inference engines."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._active_model_id: str | None = None
        self._active_model_path: Path | None = None

    @property
    def engine_name(self) -> str:
        return self.settings.tts_engine

    @property
    def active_model_id(self) -> str | None:
        return self._active_model_id

    @property
    def is_loaded(self) -> bool:
        return self._active_model_id is not None

    @property
    def device_label(self) -> str:
        return "cpu"

    def load_model(self, model_id: str, model_path: str | Path) -> None:
        raise NotImplementedError

    def unload_model(self) -> None:
        raise NotImplementedError

    def invalidate_voice_cache(self, voice_id: str) -> None:
        pass

    def synthesize(
        self,
        *,
        text: str,
        voice: VoiceRecord,
        language: str = "Auto",
        speed: float = 1.0,
    ) -> SynthesisResult:
        raise NotImplementedError


class MockTTSEngine(BaseTTSEngine):
    """Deterministic lightweight TTS engine for local UI/API development & CI tests."""

    @property
    def device_label(self) -> str:
        return "mock-cpu"

    def load_model(self, model_id: str, model_path: str | Path) -> None:
        with self._lock:
            self._active_model_id = model_id
            self._active_model_path = Path(model_path)
            logger.info("[MockTTSEngine] Loaded model: %s (%s)", model_id, model_path)

    def unload_model(self) -> None:
        with self._lock:
            self._active_model_id = None
            self._active_model_path = None

    def synthesize(
        self,
        *,
        text: str,
        voice: VoiceRecord,
        language: str = "Auto",
        speed: float = 1.0,
    ) -> SynthesisResult:
        with self._lock:
            if not self.is_loaded:
                raise EngineNotReadyError(
                    "No TTS model is currently loaded. Download and load a model via /v1/models first."
                )

            t0 = time.perf_counter()
            sr = TARGET_SAMPLE_RATE
            # Deterministic pitch derived from voice.id so different voices sound distinct
            digest = hashlib.sha256(voice.id.encode("utf-8")).digest()
            base_freq = 180.0 + (digest[0] % 180)
            duration = max(0.8, min(15.0, len(text) * 0.12))
            t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)

            # Speech-like harmonic envelope modulated by text characters
            syllable_rate = 4.2
            envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * syllable_rate * t)
            fade_len = min(int(0.05 * sr), len(t) // 4)
            if fade_len > 0:
                envelope[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                envelope[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

            wave = (
                0.55 * np.sin(2.0 * np.pi * base_freq * t)
                + 0.25 * np.sin(2.0 * np.pi * base_freq * 2.0 * t)
                + 0.10 * np.sin(2.0 * np.pi * base_freq * 3.0 * t)
            ) * envelope * 0.45
            audio = wave.astype(np.float32)

            if abs(speed - 1.0) >= 1e-3:
                audio = apply_speed(audio, sr, speed)

            elapsed = time.perf_counter() - t0
            return SynthesisResult(
                audio=audio,
                sample_rate=sr,
                generation_seconds=round(elapsed, 4),
                audio_duration=round(len(audio) / sr, 3),
            )


def _cuda_graph_safe_sample_logits(
    logits,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    do_sample: bool,
    suppress_mask=None,
    suppress_tokens=None,
):
    """CUDA-graph-safe categorical sampler equivalent to faster_qwen3_tts.sampling.sample_logits.

    PyTorch 2.4 (Jetson L4T r36.4) fails to capture `torch.multinomial` inside
    `torch.cuda.graph(...)`. Using the exponential-race / Gumbel-max identity
    `argmax(probs / Exp(1))` produces the exact same categorical distribution
    without triggering host syncs or unsupported capture ops.
    """
    import torch
    import torch.nn.functional as F

    logits = logits.clone()
    if suppress_mask is not None:
        logits[..., suppress_mask] = float("-inf")
    if suppress_tokens:
        logits[..., list(suppress_tokens)] = float("-inf")
    if not do_sample:
        return torch.argmax(logits, dim=-1)
    logits = logits / temperature
    if top_k > 0:
        topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = torch.where(
            logits < topk_vals[..., -1:],
            torch.full_like(logits, float("-inf")),
            logits,
        )
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits.float(), dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 0] = False
        sorted_logits[sorted_indices_to_remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(-1, sorted_indices, sorted_logits)
    probs = F.softmax(logits.float(), dim=-1)
    exp_noise = torch.empty_like(probs).exponential_(1.0).clamp_min_(1e-12)
    return torch.argmax(probs / exp_noise, dim=-1)


def _patch_faster_qwen3_for_torch24() -> None:
    """Patch faster_qwen3_tts sampling for PyTorch < 2.5 CUDA graph capture compatibility."""
    import torch

    ver_parts = torch.__version__.split("+", 1)[0].split(".")
    try:
        major_minor = (int(ver_parts[0]), int(ver_parts[1]))
    except (IndexError, ValueError):
        return
    if major_minor >= (2, 5):
        return

    import faster_qwen3_tts.sampling as sampling_mod

    if getattr(sampling_mod.sample_logits, "_tts_wrapper_patched", False):
        return

    _cuda_graph_safe_sample_logits._tts_wrapper_patched = True  # type: ignore[attr-defined]
    sampling_mod.sample_logits = _cuda_graph_safe_sample_logits
    for mod_name in (
        "faster_qwen3_tts.predictor_graph",
        "faster_qwen3_tts.generate",
        "faster_qwen3_tts.streaming",
    ):
        try:
            mod = __import__(mod_name, fromlist=["sample_logits"])
            if hasattr(mod, "sample_logits"):
                mod.sample_logits = _cuda_graph_safe_sample_logits
        except Exception:
            pass
    logger.info(
        "Applied PyTorch %s CUDA-graph-safe sampling patch for faster-qwen3-tts",
        torch.__version__,
    )


class Qwen3TTSEngine(BaseTTSEngine):
    """Production Qwen3-TTS inference engine with faster-qwen3-tts (CUDA Graphs) and qwen-tts fallback."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._model: Any = None
        self._device: str = "cpu"
        self._dtype: Any = None
        self._attn_impl: str = "sdpa"
        self._using_faster: bool = False
        self._faster_disabled_due_to_error: bool = False
        self._prompt_cache: dict[str, tuple[str, Any]] = {}

    @property
    def engine_name(self) -> str:
        return "faster-qwen3" if self._using_faster else self.settings.tts_engine

    @property
    def device_label(self) -> str:
        return self._device

    def _resolve_device_and_dtype(self):
        import torch

        req_dev = self.settings.tts_device.lower()
        if req_dev == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            device = self.settings.tts_device

        req_dtype = self.settings.tts_dtype.lower()
        if req_dtype == "bfloat16":
            dtype = torch.bfloat16
        elif req_dtype == "float16":
            dtype = torch.float16
        elif req_dtype == "float32":
            dtype = torch.float32
        else:
            # auto: Jetson Orin (Ampere SM87) supports bfloat16 natively
            if device.startswith("cuda") and torch.cuda.is_available():
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

        req_attn = self.settings.tts_attn_implementation.lower()
        if req_attn == "auto":
            if device.startswith("cuda"):
                try:
                    import flash_attn  # noqa: F401

                    attn_impl = "flash_attention_2"
                except ImportError:
                    attn_impl = "sdpa"
            else:
                attn_impl = "eager"
        else:
            attn_impl = req_attn

        return device, dtype, attn_impl

    def _load_faster_model_unlocked(
        self,
        source: str,
        device: str,
        dtype: Any,
        attn_impl: str,
    ) -> Any:
        from faster_qwen3_tts import FasterQwen3TTS

        _patch_faster_qwen3_for_torch24()
        faster_attn = attn_impl if attn_impl in {"sdpa", "flash_attention_2"} else "sdpa"
        logger.info(
            "Loading FasterQwen3TTS (CUDA Graphs) from '%s' on device=%s dtype=%s attn=%s max_seq_len=%d",
            source,
            device,
            dtype,
            faster_attn,
            self.settings.tts_faster_max_seq_len,
        )
        return FasterQwen3TTS.from_pretrained(
            source,
            device=device,
            dtype=dtype,
            attn_implementation=faster_attn,
            max_seq_len=self.settings.tts_faster_max_seq_len,
        )

    def _load_standard_model_unlocked(
        self,
        source: str,
        device: str,
        dtype: Any,
        attn_impl: str,
    ) -> Any:
        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise RuntimeError(
                "Package 'qwen-tts' is not installed. Install it via `pip install qwen-tts` "
                "or set TTS_ENGINE=mock for UI/API testing without GPU weights."
            ) from exc

        logger.info(
            "Loading Qwen3TTSModel from '%s' on device=%s dtype=%s attn=%s",
            source,
            device,
            dtype,
            attn_impl,
        )

        load_kwargs: dict[str, Any] = {
            "device_map": device,
            "dtype": dtype,
        }
        if attn_impl:
            load_kwargs["attn_implementation"] = attn_impl

        try:
            return Qwen3TTSModel.from_pretrained(source, **load_kwargs)
        except TypeError:
            # Fallback if attn_implementation or dtype kwarg differs across versions
            load_kwargs.pop("attn_implementation", None)
            return Qwen3TTSModel.from_pretrained(source, **load_kwargs)

    def load_model(self, model_id: str, model_path: str | Path) -> None:
        with self._lock:
            self._unload_unlocked()

            device, dtype, attn_impl = self._resolve_device_and_dtype()
            source = str(model_path) if Path(model_path).exists() else model_id

            loaded_faster = False
            if (
                self.settings.tts_use_faster_engine
                and not self._faster_disabled_due_to_error
                and device.startswith("cuda")
            ):
                try:
                    self._model = self._load_faster_model_unlocked(source, device, dtype, attn_impl)
                    loaded_faster = True
                except ImportError:
                    logger.info(
                        "Package 'faster-qwen3-tts' is not installed; falling back to standard qwen-tts engine."
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to initialize faster-qwen3-tts (%s); falling back to standard qwen-tts engine.",
                        exc,
                    )
                    self._unload_unlocked()

            if not loaded_faster:
                self._model = self._load_standard_model_unlocked(source, device, dtype, attn_impl)

            self._device = device
            self._dtype = dtype
            self._attn_impl = attn_impl
            self._using_faster = loaded_faster
            self._active_model_id = model_id
            self._active_model_path = Path(model_path)
            self._prompt_cache.clear()
            logger.info(
                "Successfully loaded Qwen3-TTS model '%s' on %s (backend=%s)",
                model_id,
                device,
                "faster-qwen3" if loaded_faster else "qwen3",
            )

    def _unload_unlocked(self) -> None:
        self._prompt_cache.clear()
        if self._model is not None:
            del self._model
            self._model = None
        self._using_faster = False
        self._active_model_id = None
        self._active_model_path = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def unload_model(self) -> None:
        with self._lock:
            self._unload_unlocked()

    def invalidate_voice_cache(self, voice_id: str) -> None:
        with self._lock:
            self._prompt_cache.pop(voice_id, None)
            faster_cache = getattr(self._model, "_voice_prompt_cache", None)
            if isinstance(faster_cache, dict):
                stale_keys = [
                    key
                    for key in faster_cache
                    if isinstance(key, tuple) and key and voice_id in str(key[0])
                ]
                for key in stale_keys:
                    faster_cache.pop(key, None)

    def _get_or_create_prompt(self, voice: VoiceRecord) -> Any:
        cache_sig = f"{voice.updated_at.isoformat()}|{voice.ref_text}|{voice.clip_path}"
        cached = self._prompt_cache.get(voice.id)
        if cached is not None and cached[0] == cache_sig:
            return cached[1]

        ref_text = voice.ref_text.strip()
        x_vector_only = not bool(ref_text)
        logger.info(
            "Building voice_clone_prompt for voice=%s (mode=%s, clip=%.2fs)",
            voice.id,
            "x_vector" if x_vector_only else "icl",
            voice.clip_duration,
        )
        prompt = self._model.create_voice_clone_prompt(
            ref_audio=str(voice.clip_path),
            ref_text=ref_text if ref_text else None,
            x_vector_only_mode=x_vector_only,
        )
        self._prompt_cache[voice.id] = (cache_sig, prompt)
        return prompt

    def _fallback_to_standard_unlocked(self) -> None:
        model_id = self._active_model_id
        model_path = self._active_model_path
        device = self._device
        dtype = self._dtype
        attn_impl = self._attn_impl
        if not model_id or not model_path:
            raise EngineNotReadyError("Cannot fallback: active model metadata is missing.")

        source = str(model_path) if Path(model_path).exists() else model_id
        self._unload_unlocked()
        if dtype is None:
            device, dtype, attn_impl = self._resolve_device_and_dtype()
        self._model = self._load_standard_model_unlocked(source, device, dtype, attn_impl)
        self._device = device
        self._dtype = dtype
        self._attn_impl = attn_impl
        self._using_faster = False
        self._active_model_id = model_id
        self._active_model_path = Path(model_path)

    def _synthesize_standard_unlocked(
        self,
        *,
        text: str,
        voice: VoiceRecord,
        lang_arg: str,
    ) -> tuple[Any, int]:
        prompt = self._get_or_create_prompt(voice)
        return self._model.generate_voice_clone(
            text=text,
            language=lang_arg,
            voice_clone_prompt=prompt,
        )

    def synthesize(
        self,
        *,
        text: str,
        voice: VoiceRecord,
        language: str = "Auto",
        speed: float = 1.0,
    ) -> SynthesisResult:
        with self._lock:
            if self._model is None or not self.is_loaded:
                raise EngineNotReadyError(
                    "No Qwen3-TTS model is loaded. Download and load a model via /v1/models first."
                )

            t0 = time.perf_counter()
            lang_arg = language if language and language.strip() else "Auto"

            if self._using_faster:
                ref_text = voice.ref_text.strip()
                xvec_only = not bool(ref_text)
                try:
                    wavs, sr = self._model.generate_voice_clone(
                        text=text,
                        language=lang_arg,
                        ref_audio=str(voice.clip_path),
                        ref_text=ref_text,
                        xvec_only=xvec_only,
                    )
                except (ValueError, NotImplementedError):
                    raise
                except Exception as exc:
                    logger.warning(
                        "faster-qwen3-tts synthesis failed (%s); falling back to standard qwen-tts engine and retrying.",
                        exc,
                    )
                    self._faster_disabled_due_to_error = True
                    self._fallback_to_standard_unlocked()
                    wavs, sr = self._synthesize_standard_unlocked(
                        text=text,
                        voice=voice,
                        lang_arg=lang_arg,
                    )
            else:
                wavs, sr = self._synthesize_standard_unlocked(
                    text=text,
                    voice=voice,
                    lang_arg=lang_arg,
                )

            audio = np.asarray(wavs[0], dtype=np.float32)
            if audio.ndim > 1:
                audio = np.mean(audio, axis=-1, dtype=np.float32)

            if abs(speed - 1.0) >= 1e-3:
                audio = apply_speed(audio, int(sr), speed)

            elapsed = time.perf_counter() - t0
            result = SynthesisResult(
                audio=audio,
                sample_rate=int(sr),
                generation_seconds=round(elapsed, 4),
                audio_duration=round(len(audio) / int(sr), 3),
            )
            logger.info(
                "Synthesized voice=%s backend=%s audio=%.2fs gen=%.2fs rtf=%.2fx",
                voice.id,
                self.engine_name,
                result.audio_duration,
                result.generation_seconds,
                result.rtf,
            )
            return result


def create_tts_engine(settings: Settings) -> BaseTTSEngine:
    if settings.tts_engine == "mock":
        return MockTTSEngine(settings)
    return Qwen3TTSEngine(settings)


def get_hardware_info() -> tuple[bool, str | None]:
    return _detect_cuda()
