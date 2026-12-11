#!/usr/bin/env python3
"""CLI tool to pre-download Qwen3-TTS models from Hugging Face or China mirror.

Examples:
    python scripts/download_model.py
    python scripts/download_model.py --source official
    python scripts/download_model.py --repo Qwen/Qwen3-TTS-12Hz-1.7B-Base --models-dir ./data/models
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import HF_MIRRORS, Settings  # noqa: E402
from app.services.model_manager import ModelManager  # noqa: E402
from app.services.tts_engine import MockTTSEngine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-download Qwen3-TTS models for offline/Jetson use.")
    parser.add_argument(
        "--repo",
        default="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        help="Hugging Face repo ID (default: Qwen/Qwen3-TTS-12Hz-0.6B-Base)",
    )
    parser.add_argument(
        "--source",
        choices=["mirror", "official", "custom"],
        default="mirror",
        help="mirror (hf-mirror.com), official (huggingface.co), or custom",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="Custom Hugging Face endpoint URL when --source=custom",
    )
    parser.add_argument(
        "--models-dir",
        default="./data/models",
        help="Target models directory (default: ./data/models)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN"),
        help="Optional Hugging Face access token",
    )
    args = parser.parse_args()

    endpoint = args.endpoint if args.source == "custom" else HF_MIRRORS[args.source]
    print(f"[download_model] Repo:     {args.repo}")
    print(f"[download_model] Endpoint: {endpoint}")
    print(f"[download_model] Target:   {Path(args.models_dir).resolve()}")

    settings = Settings(
        TTS_MODELS_DIR=Path(args.models_dir),
        HF_ENDPOINT=endpoint,
        HF_TOKEN=args.token,
        TTS_ENGINE="qwen3",
    )
    # Use lightweight engine placeholder because we only download files here
    engine = MockTTSEngine(settings)
    manager = ModelManager(settings, engine)
    local_dir = manager.download_sync(args.repo, source=args.source, endpoint=args.endpoint)
    print(f"[download_model] Completed! Saved to: {local_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
