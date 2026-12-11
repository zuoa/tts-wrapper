from __future__ import annotations

import shutil
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from app.schemas import VoiceInfo


@dataclass
class VoiceRecord:
    id: str
    name: str
    description: str
    language: str
    ref_text: str
    original_path: Path
    clip_path: Path
    original_duration: float
    clip_duration: float
    clip_start: float
    clip_end: float
    sample_rate: int
    created_at: datetime
    updated_at: datetime

    @property
    def clone_mode(self) -> str:
        return "icl" if self.ref_text.strip() else "x_vector"

    def to_schema(self) -> VoiceInfo:
        return VoiceInfo(
            id=self.id,
            name=self.name,
            description=self.description,
            language=self.language,
            ref_text=self.ref_text,
            clone_mode="icl" if self.ref_text.strip() else "x_vector",
            original_duration=self.original_duration,
            clip_duration=self.clip_duration,
            clip_start=self.clip_start,
            clip_end=self.clip_end,
            sample_rate=self.sample_rate,
            created_at=self.created_at,
            updated_at=self.updated_at,
            sample_url=f"/v1/voices/{self.id}/sample",
            original_url=f"/v1/voices/{self.id}/sample?kind=original",
        )


class VoiceStore:
    """Thread-safe SQLite + filesystem persistence for cloned voices."""

    def __init__(self, db_path: Path, voices_dir: Path) -> None:
        self._db_path = db_path
        self._voices_dir = voices_dir
        self._lock = threading.Lock()
        self._voices_dir.mkdir(parents=True, exist_ok=True)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS voices (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    language TEXT NOT NULL DEFAULT 'Auto',
                    ref_text TEXT NOT NULL DEFAULT '',
                    original_path TEXT NOT NULL,
                    clip_path TEXT NOT NULL,
                    original_duration REAL NOT NULL,
                    clip_duration REAL NOT NULL,
                    clip_start REAL NOT NULL,
                    clip_end REAL NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> VoiceRecord:
        return VoiceRecord(
            id=row["id"],
            name=row["name"],
            description=row["description"],
            language=row["language"],
            ref_text=row["ref_text"],
            original_path=Path(row["original_path"]),
            clip_path=Path(row["clip_path"]),
            original_duration=float(row["original_duration"]),
            clip_duration=float(row["clip_duration"]),
            clip_start=float(row["clip_start"]),
            clip_end=float(row["clip_end"]),
            sample_rate=int(row["sample_rate"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def create(
        self,
        *,
        name: str,
        description: str,
        language: str,
        ref_text: str,
        original_audio: np.ndarray,
        clip_audio: np.ndarray,
        sample_rate: int,
        original_duration: float,
        clip_duration: float,
        clip_start: float,
        clip_end: float,
    ) -> VoiceRecord:
        voice_id = f"voice_{uuid.uuid4().hex[:12]}"
        voice_dir = self._voices_dir / voice_id
        voice_dir.mkdir(parents=True, exist_ok=True)

        original_path = voice_dir / "original.wav"
        clip_path = voice_dir / "reference.wav"

        sf.write(str(original_path), original_audio, sample_rate, subtype="PCM_16")
        sf.write(str(clip_path), clip_audio, sample_rate, subtype="PCM_16")

        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO voices (
                    id, name, description, language, ref_text,
                    original_path, clip_path,
                    original_duration, clip_duration, clip_start, clip_end,
                    sample_rate, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    voice_id,
                    name.strip(),
                    description.strip(),
                    language,
                    ref_text.strip(),
                    str(original_path),
                    str(clip_path),
                    original_duration,
                    clip_duration,
                    clip_start,
                    clip_end,
                    sample_rate,
                    now_iso,
                    now_iso,
                ),
            )
            conn.commit()

        return VoiceRecord(
            id=voice_id,
            name=name.strip(),
            description=description.strip(),
            language=language,
            ref_text=ref_text.strip(),
            original_path=original_path,
            clip_path=clip_path,
            original_duration=original_duration,
            clip_duration=clip_duration,
            clip_start=clip_start,
            clip_end=clip_end,
            sample_rate=sample_rate,
            created_at=now,
            updated_at=now,
        )

    def list_all(self) -> list[VoiceRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM voices ORDER BY created_at DESC").fetchall()
        return [self._row_to_record(r) for r in rows]

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM voices").fetchone()
        return int(row["cnt"]) if row else 0

    def get(self, voice_id_or_name: str) -> VoiceRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM voices WHERE id = ?", (voice_id_or_name,)).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM voices WHERE LOWER(name) = LOWER(?) ORDER BY created_at DESC LIMIT 1",
                    (voice_id_or_name,),
                ).fetchone()
        return self._row_to_record(row) if row else None

    def update(
        self,
        voice_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        language: str | None = None,
        ref_text: str | None = None,
        clip_audio: np.ndarray | None = None,
        clip_start: float | None = None,
        clip_end: float | None = None,
        clip_duration: float | None = None,
    ) -> VoiceRecord | None:
        existing = self.get(voice_id)
        if existing is None or existing.id != voice_id:
            return None

        new_name = name.strip() if name is not None else existing.name
        new_desc = description.strip() if description is not None else existing.description
        new_lang = language if language is not None else existing.language
        new_ref_text = ref_text.strip() if ref_text is not None else existing.ref_text
        new_start = clip_start if clip_start is not None else existing.clip_start
        new_end = clip_end if clip_end is not None else existing.clip_end
        new_clip_dur = clip_duration if clip_duration is not None else existing.clip_duration

        if clip_audio is not None:
            sf.write(str(existing.clip_path), clip_audio, existing.sample_rate, subtype="PCM_16")

        now = datetime.now(timezone.utc)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE voices
                SET name = ?, description = ?, language = ?, ref_text = ?,
                    clip_start = ?, clip_end = ?, clip_duration = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_name,
                    new_desc,
                    new_lang,
                    new_ref_text,
                    new_start,
                    new_end,
                    new_clip_dur,
                    now.isoformat(),
                    voice_id,
                ),
            )
            conn.commit()

        return self.get(voice_id)

    def delete(self, voice_id: str) -> bool:
        existing = self.get(voice_id)
        if existing is None or existing.id != voice_id:
            return False

        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM voices WHERE id = ?", (voice_id,))
            conn.commit()

        voice_dir = self._voices_dir / voice_id
        if voice_dir.exists():
            shutil.rmtree(voice_dir, ignore_errors=True)
        return True
