from __future__ import annotations

import gc
import hashlib
import inspect
import logging
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.config import COSYVOICE_INLINE_TAGS, Settings
from app.services.audio_processor import TARGET_SAMPLE_RATE, apply_speed
from app.services.voice_store import VoiceRecord

logger = logging.getLogger(__name__)

_COSYVOICE_TAG_PATTERN = re.compile(
    r"(\[(?:laughter|breath|quick_breath|sigh|cough|clucking|accent|noise|hissing|vocalized-noise|lipsmack|mn)\]"
    r"|</?laughter>|</?strong>)",
    re.IGNORECASE,
)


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

    @property
    def supports_instruct(self) -> bool:
        return False

    @property
    def supported_inline_tags(self) -> tuple[str, ...]:
        return ()

    @property
    def supported_engine_types(self) -> tuple[str, ...]:
        return ("qwen3",)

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
        instruct: str | None = None,
    ) -> SynthesisResult:
        raise NotImplementedError


class MockTTSEngine(BaseTTSEngine):
    """Deterministic lightweight TTS engine for local UI/API development & CI tests."""

    @property
    def device_label(self) -> str:
        return "mock-cpu"

    @property
    def supports_instruct(self) -> bool:
        return True

    @property
    def supported_inline_tags(self) -> tuple[str, ...]:
        return tuple(COSYVOICE_INLINE_TAGS)

    @property
    def supported_engine_types(self) -> tuple[str, ...]:
        return ("qwen3", "cosyvoice")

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
        instruct: str | None = None,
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
        return "faster-qwen3" if self._using_faster else "qwen3"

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
        instruct: str | None = None,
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


def _ensure_cosyvoice_sys_path(repo_dir: Path | None) -> None:
    """Add CosyVoice repo and its Matcha-TTS submodule to sys.path when present."""
    candidates: list[Path] = []
    if repo_dir is not None:
        candidates.append(repo_dir)
    candidates.extend([Path("/opt/CosyVoice"), Path("/app/CosyVoice")])

    for base in candidates:
        if not base.exists():
            continue
        for p in (base, base / "third_party" / "Matcha-TTS"):
            if p.exists():
                p_str = str(p)
                if p_str not in sys.path:
                    sys.path.insert(0, p_str)
        break


def _patch_cosyvoice_low_mem_load() -> None:
    """Avoid 2x-3x GPU memory spikes during CosyVoiceModel.load on unified-memory devices (Jetson).

    On Ampere+ GPUs (e.g. Jetson Orin SM87) with fp16 enabled, convert llm & flow weights
    to bfloat16 (same 50% memory savings as fp16, but full fp32 exponent range so Qwen2 LLM
    activations never overflow and DiT sigma_min=1e-6 never underflows) and run llm_job /
    token2wav under bfloat16 autocast.
    """
    try:
        import functools
        import torch
        from cosyvoice.cli.model import CosyVoice2Model, CosyVoice3Model, CosyVoiceModel
    except Exception:
        return

    if getattr(CosyVoice2Model.load, "_tts_wrapper_low_mem", False):
        return

    def _wrap_llm_bf16(orig_fn):
        @functools.wraps(orig_fn)
        def _wrapped(*args, **kwargs):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for item in orig_fn(*args, **kwargs):
                    yield item

        return _wrapped

    def _wrap_flow_bf16(orig_fn):
        @functools.wraps(orig_fn)
        def _wrapped(*args, **kwargs):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = orig_fn(*args, **kwargs)
            if isinstance(out, tuple) and len(out) >= 1 and hasattr(out[0], "float"):
                return (out[0].float(), *out[1:])
            return out

        return _wrapped

    def _low_mem_load(self, llm_model, flow_model, hift_model):
        use_bf16 = bool(
            getattr(self, "fp16", False)
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )
        for attr, ckpt, strip_prefix in (
            ("llm", llm_model, False),
            ("flow", flow_model, False),
            ("hift", hift_model, True),
        ):
            module = getattr(self, attr)
            try:
                sd = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
            except TypeError:
                sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            if strip_prefix:
                sd = {k.replace("generator.", ""): v for k, v in sd.items()}
            try:
                module.load_state_dict(sd, strict=True, assign=True)
            except TypeError:
                module.load_state_dict(sd, strict=True)
            del sd
            gc.collect()
            if use_bf16 and attr in ("llm", "flow"):
                module.to(dtype=torch.bfloat16)
            module.to(self.device).eval()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if use_bf16:
            # Disable internal fp16 autocast and wrap innermost llm/flow inference in bf16 autocast
            self.fp16 = False
            self.llm.inference = _wrap_llm_bf16(self.llm.inference)
            self.flow.inference = _wrap_flow_bf16(self.flow.inference)

    _low_mem_load._tts_wrapper_low_mem = True  # type: ignore[attr-defined]
    CosyVoiceModel.load = _low_mem_load
    CosyVoice2Model.load = _low_mem_load
    CosyVoice3Model.load = _low_mem_load
    logger.info("Applied low-peak-memory BF16 CosyVoiceModel/2/3.load patch")


def _has_cosyvoice_inline_tags(text: str) -> bool:
    return bool(_COSYVOICE_TAG_PATTERN.search(text))


def _tensor_to_mono_float32(tensor: Any) -> np.ndarray:
    if hasattr(tensor, "detach"):
        arr = tensor.detach().cpu().float().numpy()
    else:
        arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim == 2:
        # CosyVoice yields [1, N] tensors
        arr = arr[0] if arr.shape[0] == 1 else np.mean(arr, axis=0, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return arr.astype(np.float32, copy=False)


class CosyVoiceEngine(BaseTTSEngine):
    """CosyVoice 2 / 3 inference engine with zero-shot cloning, inline tags, and instruct2."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._model: Any = None
        self._device: str = "cpu"
        self._cosyvoice_version: int = 2
        self._spk_cache_sigs: dict[str, str] = {}
        self._short_clip_cache: dict[str, tuple[str, Path]] = {}

    @property
    def engine_name(self) -> str:
        return f"cosyvoice{self._cosyvoice_version}" if self.is_loaded else "cosyvoice"

    @property
    def device_label(self) -> str:
        return self._device

    @property
    def supports_instruct(self) -> bool:
        return True

    @property
    def supported_inline_tags(self) -> tuple[str, ...]:
        return tuple(COSYVOICE_INLINE_TAGS)

    @property
    def supported_engine_types(self) -> tuple[str, ...]:
        return ("cosyvoice",)

    @staticmethod
    def _detect_version(model_dir: Path, model_id: str) -> int:
        if (model_dir / "cosyvoice3.yaml").exists():
            return 3
        if (model_dir / "cosyvoice2.yaml").exists():
            return 2
        if (model_dir / "cosyvoice.yaml").exists():
            return 1
        return 3 if "cosyvoice3" in model_id.lower() else 2

    def _format_prompt_text(self, ref_text: str) -> str:
        clean = ref_text.strip()
        if not clean:
            return ""
        if self._cosyvoice_version >= 3 and "<|endofprompt|>" not in clean:
            return f"You are a helpful assistant.<|endofprompt|>{clean}"
        return clean

    def _format_cross_lingual_text(self, text: str) -> str:
        if self._cosyvoice_version >= 3 and "<|endofprompt|>" not in text:
            return f"You are a helpful assistant.<|endofprompt|>{text}"
        return text

    def _format_instruct_text(self, instruct: str) -> str:
        clean = instruct.strip()
        if "<|endofprompt|>" in clean:
            return clean
        if self._cosyvoice_version >= 3:
            if not clean.lower().startswith("you are a helpful assistant"):
                clean = f"You are a helpful assistant. {clean}"
            return f"{clean}<|endofprompt|>"
        return f"{clean}<|endofprompt|>"

    def load_model(self, model_id: str, model_path: str | Path) -> None:
        with self._lock:
            self._unload_unlocked()
            _ensure_cosyvoice_sys_path(self.settings.tts_cosyvoice_repo_dir)

            try:
                from cosyvoice.cli.cosyvoice import AutoModel
            except ImportError as exc:
                raise RuntimeError(
                    "CosyVoice runtime is not installed. Use the CosyVoice Docker image "
                    "(Dockerfile.cosyvoice.jetson / Dockerfile.cosyvoice.cuda) or set "
                    "TTS_COSYVOICE_REPO_DIR to a cloned FunAudioLLM/CosyVoice repository."
                ) from exc

            _patch_cosyvoice_low_mem_load()

            model_dir = Path(model_path)
            source = str(model_dir) if model_dir.exists() else model_id
            version = self._detect_version(model_dir, model_id)
            cuda_ok, _ = _detect_cuda()
            use_cuda = cuda_ok and self.settings.tts_device.lower() != "cpu"
            fp16 = bool(self.settings.tts_cosyvoice_fp16 and use_cuda)

            kwargs: dict[str, Any] = {"model_dir": source, "fp16": fp16}
            if use_cuda and self.settings.tts_cosyvoice_load_trt:
                kwargs["load_trt"] = True
            if use_cuda and self.settings.tts_cosyvoice_load_vllm and version >= 2:
                kwargs["load_vllm"] = True

            logger.info(
                "Loading CosyVoice%d model from '%s' (cuda=%s, fp16=%s, trt=%s, vllm=%s)",
                version,
                source,
                use_cuda,
                fp16,
                kwargs.get("load_trt", False),
                kwargs.get("load_vllm", False),
            )
            try:
                self._model = AutoModel(**kwargs)
            except TypeError:
                # Fallback for older AutoModel / CosyVoice v1 signatures
                self._model = AutoModel(model_dir=source, fp16=fp16)

            self._device = "cuda:0" if use_cuda else "cpu"
            self._cosyvoice_version = version
            self._active_model_id = model_id
            self._active_model_path = model_dir
            self._spk_cache_sigs.clear()
            logger.info(
                "Successfully loaded CosyVoice%d model '%s' on %s (sr=%s)",
                version,
                model_id,
                self._device,
                getattr(self._model, "sample_rate", TARGET_SAMPLE_RATE),
            )

    def _unload_unlocked(self) -> None:
        self._spk_cache_sigs.clear()
        self._clear_short_clip_cache()
        if self._model is not None:
            del self._model
            self._model = None
        self._active_model_id = None
        self._active_model_path = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _clear_short_clip_cache(self, voice_id: str | None = None) -> None:
        targets = [voice_id] if voice_id is not None else list(self._short_clip_cache.keys())
        for vid in targets:
            entry = self._short_clip_cache.pop(vid, None)
            if entry is not None:
                try:
                    entry[1].unlink(missing_ok=True)
                except OSError:
                    pass

    def unload_model(self) -> None:
        with self._lock:
            self._unload_unlocked()

    def invalidate_voice_cache(self, voice_id: str) -> None:
        with self._lock:
            self._spk_cache_sigs.pop(voice_id, None)
            self._clear_short_clip_cache(voice_id)
            frontend = getattr(self._model, "frontend", None)
            spk2info = getattr(frontend, "spk2info", None)
            if isinstance(spk2info, dict):
                spk2info.pop(voice_id, None)

    def _get_prompt_wav_path(self, voice: VoiceRecord, *, max_seconds: float | None = None) -> str:
        """Return voice clip path, optionally trimmed to `max_seconds` for low-memory CosyVoice prompts."""
        if max_seconds is None or voice.clip_duration <= max_seconds + 0.5:
            return str(voice.clip_path)

        sig = f"{voice.updated_at.isoformat()}|{voice.clip_path}|{max_seconds:.1f}"
        cached = self._short_clip_cache.get(voice.id)
        if cached is not None and cached[0] == sig and cached[1].exists():
            return str(cached[1])

        try:
            import tempfile
            import soundfile as sf

            audio, sr = sf.read(str(voice.clip_path), dtype="float32", always_2d=False)
            max_samples = int(max_seconds * sr)
            if len(audio) <= max_samples:
                return str(voice.clip_path)
            self._clear_short_clip_cache(voice.id)
            tmp = tempfile.NamedTemporaryFile(
                prefix=f"cv_prompt_{voice.id}_",
                suffix=".wav",
                delete=False,
            )
            tmp.close()
            tmp_path = Path(tmp.name)
            sf.write(str(tmp_path), audio[:max_samples], sr, subtype="PCM_16")
            self._short_clip_cache[voice.id] = (sig, tmp_path)
            logger.info(
                "Trimmed CosyVoice prompt clip for voice=%s from %.1fs to %.1fs to save GPU memory",
                voice.id,
                voice.clip_duration,
                max_seconds,
            )
            return str(tmp_path)
        except Exception as exc:
            logger.debug("Failed to trim CosyVoice prompt clip (%s); using original clip", exc)
            return str(voice.clip_path)

    @staticmethod
    def _split_text_segments(text: str, max_chars: int = 80) -> list[str]:
        """Split very long text along sentence boundaries so CosyVoice Flow DiT stays within edge GPU RAM."""
        stripped = text.strip()
        if len(stripped) <= max_chars:
            return [stripped]

        # 1. Split by sentence-ending punctuation first
        parts = re.split(r"(?<=[。！？；!?;\n])", stripped)
        sentences = [p.strip() for p in parts if p and p.strip()]

        # 2. Sub-split any sentence still longer than max_chars by commas/pauses
        refined: list[str] = []
        for sent in sentences:
            if len(sent) <= max_chars:
                refined.append(sent)
                continue
            sub_parts = re.split(r"(?<=[，,、：:])", sent)
            buf = ""
            for sp in sub_parts:
                sp = sp.strip()
                if not sp:
                    continue
                if buf and len(buf) + len(sp) > max_chars:
                    refined.append(buf)
                    buf = sp
                else:
                    buf += sp
            if buf:
                refined.append(buf)

        # 3. Merge tiny trailing fragments (< 6 chars) with neighbor when safe
        merged: list[str] = []
        for seg in refined:
            if merged and len(merged[-1]) + len(seg) <= max_chars:
                merged[-1] += seg
            else:
                merged.append(seg)
        return merged or [stripped]

    def _ensure_zero_shot_spk_cached(self, voice: VoiceRecord, prompt_text: str) -> str:
        sig = f"{voice.updated_at.isoformat()}|{prompt_text}|{voice.clip_path}"
        if self._spk_cache_sigs.get(voice.id) == sig:
            return voice.id

        add_fn = getattr(self._model, "add_zero_shot_spk", None)
        if callable(add_fn):
            try:
                add_fn(prompt_text, str(voice.clip_path), voice.id)
                self._spk_cache_sigs[voice.id] = sig
                return voice.id
            except Exception as exc:
                logger.debug("CosyVoice add_zero_shot_spk skipped (%s); using direct wav", exc)
        return ""

    @staticmethod
    def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            sig = inspect.signature(fn)
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                return fn(*args, **kwargs)
            filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
            return fn(*args, **filtered)
        except (TypeError, ValueError):
            return fn(*args, **kwargs)

    def synthesize(
        self,
        *,
        text: str,
        voice: VoiceRecord,
        language: str = "Auto",
        speed: float = 1.0,
        instruct: str | None = None,
    ) -> SynthesisResult:
        with self._lock:
            if self._model is None or not self.is_loaded:
                raise EngineNotReadyError(
                    "No CosyVoice model is loaded. Download and load a CosyVoice 2/3 model via /v1/models first."
                )

            t0 = time.perf_counter()
            sr = int(getattr(self._model, "sample_rate", TARGET_SAMPLE_RATE))
            clean_instruct = (instruct or "").strip()
            ref_text = voice.ref_text.strip()
            segments = self._split_text_segments(text, max_chars=80)

            chunks: list[np.ndarray] = []
            mode = "zero_shot"
            try:
                import torch

                ctx = torch.inference_mode()
            except Exception:
                from contextlib import nullcontext

                ctx = nullcontext()

            try:
                with ctx:
                    for seg_idx, seg_text in enumerate(segments):
                        has_tags = _has_cosyvoice_inline_tags(seg_text)
                        if clean_instruct and hasattr(self._model, "inference_instruct2"):
                            mode = "instruct2"
                            prompt_wav = self._get_prompt_wav_path(voice, max_seconds=10.0)
                            instruct_text = self._format_instruct_text(clean_instruct)
                            gen = self._call_with_supported_kwargs(
                                self._model.inference_instruct2,
                                seg_text,
                                instruct_text,
                                prompt_wav,
                                stream=False,
                                speed=speed,
                            )
                        elif (not ref_text or has_tags) and hasattr(self._model, "inference_cross_lingual"):
                            mode = "cross_lingual"
                            prompt_wav = self._get_prompt_wav_path(voice, max_seconds=10.0)
                            cross_text = self._format_cross_lingual_text(seg_text)
                            gen = self._call_with_supported_kwargs(
                                self._model.inference_cross_lingual,
                                cross_text,
                                prompt_wav,
                                stream=False,
                                speed=speed,
                            )
                        else:
                            mode = "zero_shot"
                            prompt_text = self._format_prompt_text(ref_text)
                            cached_spk_id = self._ensure_zero_shot_spk_cached(voice, prompt_text)
                            if cached_spk_id:
                                gen = self._call_with_supported_kwargs(
                                    self._model.inference_zero_shot,
                                    seg_text,
                                    "",
                                    "",
                                    zero_shot_spk_id=cached_spk_id,
                                    stream=False,
                                    speed=speed,
                                )
                            else:
                                gen = self._call_with_supported_kwargs(
                                    self._model.inference_zero_shot,
                                    seg_text,
                                    prompt_text,
                                    str(voice.clip_path),
                                    stream=False,
                                    speed=speed,
                                )

                        seg_chunks: list[np.ndarray] = []
                        for item in gen:
                            speech = item["tts_speech"] if isinstance(item, dict) else item
                            seg_chunks.append(_tensor_to_mono_float32(speech))
                        if seg_chunks:
                            chunks.extend(seg_chunks)
                            if seg_idx < len(segments) - 1:
                                # Brief natural pause between split segments
                                chunks.append(np.zeros(int(sr * 0.12), dtype=np.float32))
                        try:
                            import torch

                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
            except RuntimeError as exc:
                msg = str(exc)
                if "NVML_SUCCESS" in msg or "out of memory" in msg.lower():
                    raise RuntimeError(
                        "CUDA/Jetson unified memory OOM during CosyVoice synthesis. "
                        "Try shorter text, ensure no other TTS model is loaded simultaneously, or retry."
                    ) from exc
                raise
            finally:
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

            if not chunks:
                raise RuntimeError("CosyVoice synthesis returned no audio frames.")

            audio = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]

            elapsed = time.perf_counter() - t0
            result = SynthesisResult(
                audio=audio,
                sample_rate=sr,
                generation_seconds=round(elapsed, 4),
                audio_duration=round(len(audio) / sr, 3),
            )
            logger.info(
                "Synthesized voice=%s backend=%s mode=%s segments=%d audio=%.2fs gen=%.2fs rtf=%.2fx",
                voice.id,
                self.engine_name,
                mode,
                len(segments),
                result.audio_duration,
                result.generation_seconds,
                result.rtf,
            )
            return result


class AutoTTSEngine(BaseTTSEngine):
    """Multi-engine router that dispatches models to Qwen3TTSEngine or CosyVoiceEngine."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._backends: dict[str, BaseTTSEngine] = {
            "qwen3": Qwen3TTSEngine(settings),
            "cosyvoice": CosyVoiceEngine(settings),
        }
        self._active_backend_key: str | None = None

    @staticmethod
    def _resolve_backend_key(model_id: str, model_path: str | Path) -> str:
        p = Path(model_path)
        if p.exists() and (
            (p / "cosyvoice3.yaml").exists()
            or (p / "cosyvoice2.yaml").exists()
            or (p / "cosyvoice.yaml").exists()
        ):
            return "cosyvoice"
        if "cosyvoice" in model_id.lower():
            return "cosyvoice"
        return "qwen3"

    @property
    def _active_backend(self) -> BaseTTSEngine | None:
        if self._active_backend_key is None:
            return None
        return self._backends.get(self._active_backend_key)

    @property
    def engine_name(self) -> str:
        backend = self._active_backend
        return backend.engine_name if backend is not None else "auto"

    @property
    def active_model_id(self) -> str | None:
        backend = self._active_backend
        return backend.active_model_id if backend is not None else None

    @property
    def is_loaded(self) -> bool:
        backend = self._active_backend
        return backend.is_loaded if backend is not None else False

    @property
    def device_label(self) -> str:
        backend = self._active_backend
        return backend.device_label if backend is not None else "auto"

    @property
    def supports_instruct(self) -> bool:
        backend = self._active_backend
        return backend.supports_instruct if backend is not None else True

    @property
    def supported_inline_tags(self) -> tuple[str, ...]:
        backend = self._active_backend
        return backend.supported_inline_tags if backend is not None else ()

    @property
    def supported_engine_types(self) -> tuple[str, ...]:
        return ("qwen3", "cosyvoice")

    def load_model(self, model_id: str, model_path: str | Path) -> None:
        with self._lock:
            target_key = self._resolve_backend_key(model_id, model_path)
            if self._active_backend_key is not None and self._active_backend_key != target_key:
                self._backends[self._active_backend_key].unload_model()
                self._active_backend_key = None
            target = self._backends[target_key]
            target.load_model(model_id, model_path)
            self._active_backend_key = target_key
            self._active_model_id = model_id
            self._active_model_path = Path(model_path)

    def unload_model(self) -> None:
        with self._lock:
            if self._active_backend_key is not None:
                self._backends[self._active_backend_key].unload_model()
                self._active_backend_key = None
            self._active_model_id = None
            self._active_model_path = None

    def invalidate_voice_cache(self, voice_id: str) -> None:
        with self._lock:
            for backend in self._backends.values():
                backend.invalidate_voice_cache(voice_id)

    def synthesize(
        self,
        *,
        text: str,
        voice: VoiceRecord,
        language: str = "Auto",
        speed: float = 1.0,
        instruct: str | None = None,
    ) -> SynthesisResult:
        with self._lock:
            backend = self._active_backend
            if backend is None or not backend.is_loaded:
                raise EngineNotReadyError(
                    "No TTS model is currently loaded. Download and load a model via /v1/models first."
                )
            return backend.synthesize(
                text=text,
                voice=voice,
                language=language,
                speed=speed,
                instruct=instruct,
            )


def create_tts_engine(settings: Settings) -> BaseTTSEngine:
    if settings.tts_engine == "mock":
        return MockTTSEngine(settings)
    if settings.tts_engine == "cosyvoice":
        return CosyVoiceEngine(settings)
    if settings.tts_engine == "auto":
        return AutoTTSEngine(settings)
    return Qwen3TTSEngine(settings)


def get_hardware_info() -> tuple[bool, str | None]:
    return _detect_cuda()
