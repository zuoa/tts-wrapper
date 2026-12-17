from __future__ import annotations

import io
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from app.services.audio_processor import (
    TARGET_SAMPLE_RATE,
    _normalize_peak,
    _resample_audio,
    _to_mono_float32,
    is_ffmpeg_available,
)

logger = logging.getLogger(__name__)

CLEARVOICE_REPO_ID = "alibabasglab/MossFormer2_SE_48K"
CLEARVOICE_MODEL_NAME = "MossFormer2_SE_48K"

_CLEARVOICE_SUBPROCESS_SCRIPT = r"""
import os
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

work_dir = Path(sys.argv[1])
input_wav = sys.argv[2]
output_wav = sys.argv[3]
hf_endpoint = sys.argv[4]
hf_token = sys.argv[5] or None
repo_id = sys.argv[6]
model_name = sys.argv[7]

ckpt_dir = work_dir / "checkpoints" / model_name
ckpt_dir.mkdir(parents=True, exist_ok=True)
if not (ckpt_dir / "last_best_checkpoint.pt").exists():
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(ckpt_dir),
        endpoint=hf_endpoint,
        token=hf_token,
    )

os.chdir(str(work_dir))
# Clear sys.argv so clearvoice's yamlargparse does not parse our script arguments
sys.argv = [sys.argv[0]]

from clearvoice import ClearVoice

cv = ClearVoice(task="speech_enhancement", model_names=[model_name])
enhanced = cv(input_path=input_wav, online_write=False)
cv.write(enhanced, output_path=output_wav)
"""


def _is_clearvoice_installed() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("clearvoice") is not None
    except Exception:
        return False


def _enhance_with_clearvoice(
    audio: np.ndarray,
    sr: int,
    *,
    models_dir: Path,
    hf_endpoint: str,
    hf_token: str | None = None,
    timeout_seconds: int = 240,
) -> tuple[np.ndarray, int]:
    """Run ClearVoice MossFormer2_SE_48K in an isolated CPU subprocess (0 GPU RAM)."""
    work_dir = models_dir / "clearvoice"
    work_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="tts_cv_se_") as tmp_dir:
        in_path = Path(tmp_dir) / "in.wav"
        out_path = Path(tmp_dir) / "out.wav"
        sf.write(str(in_path), audio, sr, subtype="PCM_16")

        env = os.environ.copy()
        # Force CPU so voice enhancement never competes with TTS GPU memory on Jetson
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HF_ENDPOINT"] = hf_endpoint

        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                _CLEARVOICE_SUBPROCESS_SCRIPT,
                str(work_dir),
                str(in_path),
                str(out_path),
                hf_endpoint,
                hf_token or "",
                CLEARVOICE_REPO_ID,
                CLEARVOICE_MODEL_NAME,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode != 0 or not out_path.exists():
            err = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise RuntimeError(f"ClearVoice subprocess failed (code={proc.returncode}): {err}")

        enhanced, out_sr = sf.read(str(out_path), dtype="float32", always_2d=False)
        mono = _to_mono_float32(enhanced)
        resampled = _resample_audio(mono, int(out_sr), TARGET_SAMPLE_RATE)
        logger.info(
            "Enhanced reference clip via ClearVoice %s (CPU) in %.2fs",
            CLEARVOICE_MODEL_NAME,
            time.perf_counter() - t0,
        )
        return _normalize_peak(resampled), TARGET_SAMPLE_RATE


def _enhance_with_ffmpeg(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Lightweight fallback denoising via ffmpeg highpass + afftdn."""
    if not is_ffmpeg_available() or shutil.which("ffmpeg") is None:
        return audio, sr

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="FLOAT")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "wav",
        "-i",
        "pipe:0",
        "-af",
        "highpass=f=85,afftdn=nf=-25:tn=1",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-f",
        "wav",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=buf.getvalue(), capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        logger.warning("ffmpeg fallback denoise failed; keeping original clip")
        return audio, sr

    cleaned, out_sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
    return _normalize_peak(_to_mono_float32(cleaned)), int(out_sr)


def enhance_reference_audio(
    audio: np.ndarray,
    sr: int,
    *,
    models_dir: Path,
    hf_endpoint: str = "https://hf-mirror.com",
    hf_token: str | None = None,
) -> tuple[np.ndarray, int, str]:
    """Enhance a reference voice clip to remove background noise & reverb.

    Uses ClearVoice MossFormer2_SE_48K (CPU subprocess) when installed, with automatic
    fallback to ffmpeg highpass + afftdn denoising. Returns (audio, sr, backend_used).
    """
    if len(audio) == 0:
        return audio, sr, "none"

    if _is_clearvoice_installed():
        try:
            enhanced, out_sr = _enhance_with_clearvoice(
                audio,
                sr,
                models_dir=models_dir,
                hf_endpoint=hf_endpoint,
                hf_token=hf_token,
            )
            return enhanced, out_sr, "clearvoice"
        except Exception as exc:
            logger.warning(
                "ClearVoice enhancement failed (%s); falling back to ffmpeg denoise.",
                exc,
            )

    if is_ffmpeg_available():
        cleaned, out_sr = _enhance_with_ffmpeg(audio, sr)
        return cleaned, out_sr, "ffmpeg"

    return audio, sr, "none"
