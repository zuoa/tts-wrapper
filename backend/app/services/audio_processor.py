from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SAMPLE_RATE = 24000


class AudioProcessingError(ValueError):
    """Raised when uploaded or synthesized audio cannot be processed."""


@dataclass
class ProcessedVoiceAudio:
    original_audio: np.ndarray
    clip_audio: np.ndarray
    sample_rate: int
    original_duration: float
    clip_duration: float
    clip_start: float
    clip_end: float


def is_ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1).astype(np.float32)
    # Replace NaN/Inf safely
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return arr


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio
    gcd = int(np.gcd(orig_sr, target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(audio, up, down).astype(np.float32)


def _normalize_peak(audio: np.ndarray, target_peak: float = 0.89) -> np.ndarray:
    if len(audio) == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6:
        return audio
    return (audio * (target_peak / peak)).astype(np.float32)


def decode_audio_bytes(data: bytes, filename: str = "audio.wav") -> tuple[np.ndarray, int]:
    """Decode uploaded audio bytes to mono 24kHz float32 numpy array.

    Tries soundfile directly first (WAV/FLAC/OGG), then falls back to ffmpeg
    for MP3, M4A, WebM, AAC, MP4, etc.
    """
    if not data:
        raise AudioProcessingError("Uploaded audio file is empty.")

    # Attempt native soundfile decode first
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        mono = _to_mono_float32(audio)
        resampled = _resample_audio(mono, sr, TARGET_SAMPLE_RATE)
        return _normalize_peak(resampled), TARGET_SAMPLE_RATE
    except Exception:
        pass

    # Fallback to ffmpeg for mp3/m4a/webm/aac/opus
    if not is_ffmpeg_available():
        raise AudioProcessingError(
            "Unsupported audio format or corrupted file. Install ffmpeg to decode MP3/M4A/WebM/AAC files, or upload WAV/FLAC/OGG."
        )

    suffix = Path(filename).suffix or ".bin"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp_in:
        tmp_in.write(data)
        tmp_in.flush()

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            tmp_in.name,
            "-vn",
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
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise AudioProcessingError(f"Failed to decode audio with ffmpeg: {err or 'unknown error'}")

        try:
            audio, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
            mono = _to_mono_float32(audio)
            return _normalize_peak(mono), sr
        except Exception as exc:
            raise AudioProcessingError(f"Decoded WAV stream could not be read: {exc}") from exc


def extract_best_segment(
    audio: np.ndarray,
    sr: int,
    target_seconds: float = 12.0,
    min_seconds: float = 3.0,
) -> tuple[np.ndarray, float, float]:
    """Select the clearest, most speech-rich continuous segment of length `target_seconds`.

    Uses frame-level RMS energy & adaptive noise floor (energy-based VAD) to
    avoid leading/trailing silence, background noise bursts, or clipped segments.
    """
    total_samples = len(audio)
    total_duration = total_samples / sr

    if total_duration <= target_seconds:
        return audio, 0.0, round(total_duration, 3)

    target_seconds = max(min_seconds, min(target_seconds, total_duration))

    # Frame analysis: 20ms frame, 10ms hop
    frame_len = max(1, int(sr * 0.02))
    hop_len = max(1, int(sr * 0.01))
    num_frames = max(1, (total_samples - frame_len) // hop_len + 1)

    if num_frames < 10:
        end_idx = int(target_seconds * sr)
        return audio[:end_idx], 0.0, round(end_idx / sr, 3)

    # Vectorized framing via strided view
    shape = (num_frames, frame_len)
    strides = (audio.strides[0] * hop_len, audio.strides[0])
    frames = np.lib.stride_tricks.as_strided(audio, shape=shape, strides=strides)

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak = np.max(np.abs(frames), axis=1)

    noise_floor = float(np.percentile(rms, 15))
    speech_thresh = max(noise_floor * 2.2, 0.015)
    active = (rms > speech_thresh).astype(np.float32)
    clipped = (peak > 0.985).astype(np.float32)

    win_frames = max(1, int(round(target_seconds / 0.01)))
    step_frames = max(1, int(round(0.25 / 0.01)))  # 250ms stride

    if win_frames >= num_frames:
        return audio, 0.0, round(total_duration, 3)

    best_score = -1e9
    best_start_frame = 0

    for start_f in range(0, num_frames - win_frames + 1, step_frames):
        end_f = start_f + win_frames
        win_active = active[start_f:end_f]
        win_rms = rms[start_f:end_f]
        win_clipped = clipped[start_f:end_f]

        speech_ratio = float(np.mean(win_active))
        # Reward high speech density (>= 0.70 is ideal); penalize windows padded with dead air
        ratio_score = min(speech_ratio / 0.75, 1.0)
        if speech_ratio < 0.25:
            ratio_score -= 1.0

        # Penalize leading/trailing dead silence (> 0.5s at either edge)
        edge_frames = min(50, win_frames // 4)
        leading_active = float(np.mean(win_active[:edge_frames]))
        trailing_active = float(np.mean(win_active[-edge_frames:]))
        edge_penalty = (1.0 - leading_active) * 0.35 + (1.0 - trailing_active) * 0.35

        # Active SNR proxy
        active_rms = float(np.mean(win_rms[win_active > 0.5])) if speech_ratio > 0.05 else 0.0
        snr_score = float(np.log1p(active_rms / (noise_floor + 1e-5))) * 0.35

        # Penalize clipping
        clip_penalty = float(np.mean(win_clipped)) * 2.0

        # Small preference for windows that begin/end on a brief pause (single frame low energy)
        boundary_energy = float(win_rms[0] + win_rms[-1]) * 0.5
        boundary_bonus = max(0.0, 0.08 - boundary_energy)

        score = ratio_score + snr_score + boundary_bonus - clip_penalty - edge_penalty
        if score > best_score:
            best_score = score
            best_start_frame = start_f

    start_sec = round(best_start_frame * 0.01, 3)
    start_sample = int(round(start_sec * sr))
    end_sample = min(total_samples, start_sample + int(round(target_seconds * sr)))
    end_sec = round(end_sample / sr, 3)
    return audio[start_sample:end_sample], start_sec, end_sec


def process_uploaded_voice(
    data: bytes,
    filename: str,
    *,
    min_seconds: float = 3.0,
    max_seconds: float = 65.0,
    target_clip_seconds: float = 12.0,
    auto_clip: bool = True,
    clip_start: float | None = None,
    clip_end: float | None = None,
) -> ProcessedVoiceAudio:
    """Decode, validate duration, normalize, and extract reference clip."""
    audio, sr = decode_audio_bytes(data, filename)
    original_duration = len(audio) / sr

    if original_duration < min_seconds:
        raise AudioProcessingError(
            f"Audio duration ({original_duration:.2f}s) is too short. Minimum required is {min_seconds:.1f}s."
        )
    if original_duration > max_seconds:
        raise AudioProcessingError(
            f"Audio duration ({original_duration:.2f}s) exceeds maximum allowed ({max_seconds:.1f}s)."
        )

    # Check if audio is nearly silent
    if float(np.sqrt(np.mean(audio * audio))) < 1e-4:
        raise AudioProcessingError("Uploaded audio appears to be completely silent.")

    if clip_start is not None or clip_end is not None:
        start = max(0.0, clip_start or 0.0)
        end = min(original_duration, clip_end if clip_end is not None else original_duration)
        if end - start < min_seconds:
            raise AudioProcessingError(
                f"Selected clip range ({start:.2f}s - {end:.2f}s) must be at least {min_seconds:.1f}s long."
            )
        clip_audio = audio[int(start * sr) : int(end * sr)]
        actual_start, actual_end = round(start, 3), round(end, 3)
    elif auto_clip and original_duration > target_clip_seconds:
        clip_audio, actual_start, actual_end = extract_best_segment(
            audio, sr, target_seconds=target_clip_seconds, min_seconds=min_seconds
        )
    else:
        clip_audio = audio
        actual_start, actual_end = 0.0, round(original_duration, 3)

    clip_audio = _normalize_peak(clip_audio)
    return ProcessedVoiceAudio(
        original_audio=audio,
        clip_audio=clip_audio,
        sample_rate=sr,
        original_duration=round(original_duration, 3),
        clip_duration=round(len(clip_audio) / sr, 3),
        clip_start=actual_start,
        clip_end=actual_end,
    )


def apply_speed(audio: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """Adjust playback speed. Uses ffmpeg atempo (pitch-preserving) if available."""
    if abs(speed - 1.0) < 1e-3:
        return audio

    if is_ffmpeg_available():
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV", subtype="FLOAT")
        # Chain atempo filters if needed (each supports 0.5..2.0)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-filter:a",
            f"atempo={speed:.4f}",
            "-f",
            "wav",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, input=buf.getvalue(), capture_output=True, check=False)
        if proc.returncode == 0 and proc.stdout:
            out_audio, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
            return _to_mono_float32(out_audio)

    # Lightweight fallback (simple time-axis interpolation)
    new_len = max(1, int(round(len(audio) / speed)))
    old_idx = np.linspace(0, len(audio) - 1, num=new_len)
    return np.interp(old_idx, np.arange(len(audio)), audio).astype(np.float32)


FORMAT_MEDIA_TYPES: dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "pcm": "audio/pcm",
}


def encode_audio(audio: np.ndarray, sr: int, response_format: str = "wav") -> tuple[bytes, str]:
    """Encode float32 audio array to the requested output format."""
    fmt = response_format.lower()
    audio = np.clip(_to_mono_float32(audio), -1.0, 1.0)

    if fmt == "pcm":
        pcm16 = (audio * 32767.0).astype("<i2")
        return pcm16.tobytes(), FORMAT_MEDIA_TYPES["pcm"]

    if fmt == "wav":
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue(), FORMAT_MEDIA_TYPES["wav"]

    if fmt == "flac":
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="FLAC", subtype="PCM_16")
        return buf.getvalue(), FORMAT_MEDIA_TYPES["flac"]

    if fmt == "ogg":
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="OGG", subtype="VORBIS")
        return buf.getvalue(), FORMAT_MEDIA_TYPES["ogg"]

    if fmt in {"mp3", "opus", "aac"}:
        if not is_ffmpeg_available():
            raise AudioProcessingError(
                f"Output format '{fmt}' requires ffmpeg. Use 'wav', 'flac', 'ogg', or 'pcm', or install ffmpeg."
            )
        wav_buf = io.BytesIO()
        sf.write(wav_buf, audio, sr, format="WAV", subtype="PCM_16")

        codec_args: dict[str, list[str]] = {
            "mp3": ["-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3"],
            "opus": ["-c:a", "libopus", "-b:a", "96k", "-f", "opus"],
            "aac": ["-c:a", "aac", "-b:a", "192k", "-f", "adts"],
        }
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            *codec_args[fmt],
            "pipe:1",
        ]
        proc = subprocess.run(cmd, input=wav_buf.getvalue(), capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise AudioProcessingError(f"Failed to encode audio to {fmt}: {err or 'unknown error'}")
        return proc.stdout, FORMAT_MEDIA_TYPES[fmt]

    raise AudioProcessingError(f"Unsupported output format: {response_format}")
