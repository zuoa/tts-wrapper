from __future__ import annotations

import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from app.config import HF_MIRRORS, PRESET_MODELS, Settings
from app.schemas import DownloadTaskInfo, ModelInfo
from app.services.tts_engine import BaseTTSEngine

logger = logging.getLogger(__name__)


def repo_id_to_dirname(repo_id: str) -> str:
    return repo_id.strip().replace("/", "--")


def dirname_to_repo_id(dirname: str) -> str:
    return dirname.replace("--", "/", 1)


def _dir_size_mb(path: Path) -> float:
    total = 0
    if not path.exists():
        return 0.0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 2)


def _is_valid_model_dir(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    # Check for Hugging Face, CosyVoice (cosyvoice*.yaml), or mock marker artifacts
    return (
        (path / "config.json").exists()
        or (path / "cosyvoice3.yaml").exists()
        or (path / "cosyvoice2.yaml").exists()
        or (path / "cosyvoice.yaml").exists()
        or (path / ".downloaded").exists()
        or any(path.glob("*.safetensors"))
    )


def infer_model_engine(repo_id: str, local_dir: Path | None = None) -> str:
    if local_dir is not None and local_dir.exists():
        if (
            (local_dir / "cosyvoice3.yaml").exists()
            or (local_dir / "cosyvoice2.yaml").exists()
            or (local_dir / "cosyvoice.yaml").exists()
        ):
            return "cosyvoice"
    if "cosyvoice" in repo_id.lower():
        return "cosyvoice"
    return "qwen3"


class ModelManager:
    """Manages Hugging Face / China mirror downloads, local storage, and model loading."""

    def __init__(self, settings: Settings, engine: BaseTTSEngine) -> None:
        self.settings = settings
        self.engine = engine
        self._lock = threading.Lock()
        self._tasks: dict[str, DownloadTaskInfo] = {}
        self._hf_endpoint = settings.hf_endpoint.rstrip("/")
        self.settings.models_dir.mkdir(parents=True, exist_ok=True)

    @property
    def hf_endpoint(self) -> str:
        return self._hf_endpoint

    def resolve_endpoint(self, source: str, custom_endpoint: str | None = None) -> str:
        if source == "custom":
            if not custom_endpoint or not custom_endpoint.startswith(("http://", "https://")):
                raise ValueError("Custom endpoint must be a valid http(s) URL.")
            return custom_endpoint.rstrip("/")
        return HF_MIRRORS.get(source, self._hf_endpoint).rstrip("/")

    def get_local_model_path(self, repo_id: str) -> Path:
        return self.settings.models_dir / repo_id_to_dirname(repo_id)

    def is_downloaded(self, repo_id: str) -> bool:
        return _is_valid_model_dir(self.get_local_model_path(repo_id))

    def list_models(self) -> list[ModelInfo]:
        seen: dict[str, ModelInfo] = {}
        active = self.engine.active_model_id
        supported_engines = set(self.engine.supported_engine_types)

        # 1. Include built-in presets compatible with the active engine
        for preset in PRESET_MODELS:
            preset_engine = preset.get("engine", "qwen3")
            if supported_engines and preset_engine not in supported_engines:
                continue
            repo_id = preset["repo_id"]
            local_dir = self.get_local_model_path(repo_id)
            downloaded = _is_valid_model_dir(local_dir)
            seen[repo_id] = ModelInfo(
                id=repo_id,
                name=preset["name"],
                size=preset["size"],
                description=preset["description"],
                engine=preset_engine,
                recommended=preset["recommended"] == "true",
                downloaded=downloaded,
                loaded=(active == repo_id),
                local_path=str(local_dir) if downloaded else None,
                disk_size_mb=_dir_size_mb(local_dir) if downloaded else None,
            )

        # 2. Include any custom downloaded directories in models_dir
        if self.settings.models_dir.exists():
            for entry in sorted(self.settings.models_dir.iterdir()):
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                if not _is_valid_model_dir(entry):
                    continue
                repo_id = dirname_to_repo_id(entry.name)
                inferred_engine = infer_model_engine(repo_id, entry)
                if supported_engines and inferred_engine not in supported_engines:
                    continue
                if repo_id not in seen:
                    seen[repo_id] = ModelInfo(
                        id=repo_id,
                        name=repo_id,
                        size="",
                        description="本地已下载的自定义模型",
                        engine=inferred_engine,
                        recommended=False,
                        downloaded=True,
                        loaded=(active == repo_id),
                        local_path=str(entry),
                        disk_size_mb=_dir_size_mb(entry),
                    )

        # Ensure configured default model is always listed when compatible
        default_id = self.settings.tts_default_model
        default_local = self.get_local_model_path(default_id)
        default_engine = infer_model_engine(default_id, default_local)
        if default_id not in seen and (not supported_engines or default_engine in supported_engines):
            downloaded = _is_valid_model_dir(default_local)
            seen[default_id] = ModelInfo(
                id=default_id,
                name=default_id,
                description="默认配置的 TTS 模型",
                engine=default_engine,
                recommended=True,
                downloaded=downloaded,
                loaded=(active == default_id),
                local_path=str(default_local) if downloaded else None,
                disk_size_mb=_dir_size_mb(default_local) if downloaded else None,
            )

        return list(seen.values())

    def get_task(self, task_id: str) -> DownloadTaskInfo | None:
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self) -> list[DownloadTaskInfo]:
        with self._lock:
            return sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)

    def _update_task(self, task_id: str, **updates) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            updates["updated_at"] = datetime.now(timezone.utc)
            self._tasks[task_id] = task.model_copy(update=updates)

    def start_download(
        self,
        *,
        repo_id: str,
        source: str = "mirror",
        custom_endpoint: str | None = None,
        hf_token: str | None = None,
        auto_load: bool = True,
    ) -> DownloadTaskInfo:
        endpoint = self.resolve_endpoint(source, custom_endpoint)
        self._hf_endpoint = endpoint

        task_id = f"dl_{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc)
        task = DownloadTaskInfo(
            task_id=task_id,
            repo_id=repo_id.strip(),
            endpoint=endpoint,
            status="pending",
            progress=0.0,
            message=f"Queued download from {endpoint}",
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._tasks[task_id] = task

        worker = threading.Thread(
            target=self._run_download,
            kwargs={
                "task_id": task_id,
                "repo_id": repo_id.strip(),
                "endpoint": endpoint,
                "hf_token": hf_token or self.settings.hf_token,
                "auto_load": auto_load,
            },
            daemon=True,
        )
        worker.start()
        return task

    def _run_download(
        self,
        *,
        task_id: str,
        repo_id: str,
        endpoint: str,
        hf_token: str | None,
        auto_load: bool,
    ) -> None:
        local_dir = self.get_local_model_path(repo_id)
        local_dir.mkdir(parents=True, exist_ok=True)

        try:
            self._update_task(
                task_id,
                status="downloading",
                progress=1.0,
                message=f"Connecting to {endpoint} for {repo_id}...",
            )

            if self.settings.tts_engine == "mock":
                self._mock_download(task_id, repo_id, local_dir)
            else:
                self._hf_download(
                    task_id=task_id,
                    repo_id=repo_id,
                    local_dir=local_dir,
                    endpoint=endpoint,
                    hf_token=hf_token,
                )

            if auto_load:
                self._update_task(
                    task_id,
                    status="loading",
                    progress=98.0,
                    message=f"Loading {repo_id} into inference engine...",
                    local_path=str(local_dir),
                )
                self.engine.load_model(repo_id, local_dir)

            self._update_task(
                task_id,
                status="completed",
                progress=100.0,
                message="Model ready" if auto_load else "Download completed",
                local_path=str(local_dir),
            )
        except Exception as exc:
            logger.exception("Failed to download/load model %s", repo_id)
            self._update_task(
                task_id,
                status="failed",
                error=str(exc),
                message=f"Failed: {exc}",
            )

    def _mock_download(self, task_id: str, repo_id: str, local_dir: Path) -> None:
        """Fast simulated download when TTS_ENGINE=mock."""
        (local_dir / "config.json").write_text(
            f'{{"model_type": "qwen3_tts_mock", "repo_id": "{repo_id}"}}\n',
            encoding="utf-8",
        )
        (local_dir / ".downloaded").write_text("ok\n", encoding="utf-8")
        self._update_task(
            task_id,
            progress=95.0,
            downloaded_bytes=1024,
            total_bytes=1024,
            current_file="config.json",
            message="Mock model prepared",
        )

    def _hf_download(
        self,
        *,
        task_id: str,
        repo_id: str,
        local_dir: Path,
        endpoint: str,
        hf_token: str | None,
        progress_cb: Callable[[float, int, int, str], None] | None = None,
    ) -> None:
        from huggingface_hub import HfApi, hf_hub_download

        # Set environment for huggingface_hub & hf_transfer
        os.environ["HF_ENDPOINT"] = endpoint

        api = HfApi(endpoint=endpoint, token=hf_token)
        info = api.model_info(repo_id=repo_id, files_metadata=True)
        siblings = info.siblings or []

        files: list[tuple[str, int]] = []
        total_bytes = 0
        for s in siblings:
            fname = getattr(s, "rfilename", None)
            if not fname:
                continue
            fsize = int(getattr(s, "size", 0) or 0)
            files.append((fname, fsize))
            total_bytes += fsize

        if not files:
            raise RuntimeError(f"Repository '{repo_id}' returned no downloadable files.")

        downloaded_bytes = 0
        total_files = len(files)

        for idx, (fname, fsize) in enumerate(files, start=1):
            self._update_task(
                task_id,
                current_file=fname,
                downloaded_bytes=downloaded_bytes,
                total_bytes=total_bytes,
                message=f"Downloading ({idx}/{total_files}): {fname}",
            )
            hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                local_dir=str(local_dir),
                endpoint=endpoint,
                token=hf_token,
            )
            actual_path = local_dir / fname
            file_bytes = fsize or (actual_path.stat().st_size if actual_path.exists() else 0)
            downloaded_bytes += file_bytes

            pct = (
                (downloaded_bytes / total_bytes) * 95.0
                if total_bytes > 0
                else (idx / total_files) * 95.0
            )
            pct = round(min(95.0, max(1.0, pct)), 2)
            self._update_task(
                task_id,
                progress=pct,
                downloaded_bytes=downloaded_bytes,
                total_bytes=max(total_bytes, downloaded_bytes),
                current_file=fname,
            )
            if progress_cb:
                progress_cb(pct, downloaded_bytes, total_bytes, fname)

        (local_dir / ".downloaded").write_text(f"{repo_id}\n{endpoint}\n", encoding="utf-8")

    def load_model(self, repo_id: str) -> Path:
        local_dir = self.get_local_model_path(repo_id)
        if not _is_valid_model_dir(local_dir):
            raise FileNotFoundError(
                f"Model '{repo_id}' is not downloaded locally at {local_dir}. "
                "Call POST /v1/models/download first."
            )
        self.engine.load_model(repo_id, local_dir)
        return local_dir

    def download_sync(self, repo_id: str, source: str = "mirror", endpoint: str | None = None) -> Path:
        """Synchronous download helper used at startup or by CLI scripts."""
        resolved = self.resolve_endpoint(source, endpoint)
        local_dir = self.get_local_model_path(repo_id)
        local_dir.mkdir(parents=True, exist_ok=True)
        task_id = f"sync_{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc)
        with self._lock:
            self._tasks[task_id] = DownloadTaskInfo(
                task_id=task_id,
                repo_id=repo_id,
                endpoint=resolved,
                status="downloading",
                created_at=now,
                updated_at=now,
            )
        if self.settings.tts_engine == "mock":
            self._mock_download(task_id, repo_id, local_dir)
        else:
            self._hf_download(
                task_id=task_id,
                repo_id=repo_id,
                local_dir=local_dir,
                endpoint=resolved,
                hf_token=self.settings.hf_token,
            )
        self._update_task(task_id, status="completed", progress=100.0, local_path=str(local_dir))
        return local_dir
