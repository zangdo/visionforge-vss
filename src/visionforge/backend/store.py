"""SQLite store for indexed videos, tracked events, keyframes, and TensorRT benchmarks."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from visionforge.data.schema import FrameRecord, TrackEvent
from visionforge.optimization.profiler import RuntimeBenchmarkResult, mark_pareto_runtimes


class VSSStore:
    """Relational SQLite store backing the Video Search & Profiling API."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS video_frames (
                    frame_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    timestamp_s REAL NOT NULL,
                    frame_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS track_events (
                    event_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    start_s REAL NOT NULL,
                    end_s REAL NOT NULL,
                    event_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runtime_benchmarks (
                    runtime_name TEXT PRIMARY KEY,
                    precision TEXT NOT NULL,
                    fps REAL NOT NULL,
                    map50 REAL NOT NULL,
                    bench_json TEXT NOT NULL
                );
                """
            )

    def upsert_frames(self, frames: list[FrameRecord]) -> None:
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO video_frames (frame_id, video_id, timestamp_s, frame_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(frame_id) DO UPDATE SET
                    video_id=excluded.video_id,
                    timestamp_s=excluded.timestamp_s,
                    frame_json=excluded.frame_json
                """,
                [(f.frame_id, f.video_id, f.timestamp_s, f.model_dump_json()) for f in frames],
            )

    def upsert_events(self, events: list[TrackEvent]) -> None:
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO track_events (
                    event_id, video_id, event_type, start_s, end_s, event_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    event_type=excluded.event_type,
                    start_s=excluded.start_s,
                    end_s=excluded.end_s,
                    event_json=excluded.event_json
                """,
                [
                    (e.event_id, e.video_id, e.event_type, e.start_s, e.end_s, e.model_dump_json())
                    for e in events
                ],
            )

    def upsert_benchmarks(self, results: list[RuntimeBenchmarkResult]) -> None:
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO runtime_benchmarks (runtime_name, precision, fps, map50, bench_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(runtime_name) DO UPDATE SET
                    precision=excluded.precision,
                    fps=excluded.fps,
                    map50=excluded.map50,
                    bench_json=excluded.bench_json
                """,
                [
                    (r.runtime_name, r.precision, r.fps, r.map50, r.model_dump_json())
                    for r in results
                ],
            )

    def list_video_ids(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT video_id FROM video_frames ORDER BY video_id ASC"
            ).fetchall()
        return [str(r["video_id"]) for r in rows]

    def get_frames(self, video_id: str | None = None) -> list[FrameRecord]:
        with self._connect() as conn:
            if video_id is not None:
                rows = conn.execute(
                    "SELECT frame_json FROM video_frames WHERE video_id = ? "
                    "ORDER BY timestamp_s ASC",
                    (video_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT frame_json FROM video_frames ORDER BY video_id ASC, timestamp_s ASC"
                ).fetchall()
        return [FrameRecord.model_validate_json(r["frame_json"]) for r in rows]

    def get_events(self, video_id: str | None = None) -> list[TrackEvent]:
        with self._connect() as conn:
            if video_id is not None:
                rows = conn.execute(
                    "SELECT event_json FROM track_events WHERE video_id = ? ORDER BY start_s ASC",
                    (video_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT event_json FROM track_events ORDER BY video_id ASC, start_s ASC"
                ).fetchall()
        return [TrackEvent.model_validate_json(r["event_json"]) for r in rows]

    def list_benchmarks(self) -> list[RuntimeBenchmarkResult]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT bench_json FROM runtime_benchmarks ORDER BY fps DESC"
            ).fetchall()
        items = [RuntimeBenchmarkResult.model_validate_json(r["bench_json"]) for r in rows]
        return mark_pareto_runtimes(items)
