"""FastAPI backend serving Video Search, Timeline Summarization, QA, and TensorRT Profiling."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from visionforge.backend.store import VSSStore
from visionforge.data import (
    WAREHOUSE_ZONES,
    CVHygieneConfig,
    build_demo_video_dataset,
    run_cv_hygiene_pipeline,
)
from visionforge.optimization import run_mock_optimization_matrix
from visionforge.perception import (
    ByteStyleTracker,
    MockDetectorBackend,
    VideoSearchIndex,
    extract_spatiotemporal_events,
)
from visionforge.vlm import GroundedMockVLMBackend

STATIC_DIR = Path(__file__).parent / "static"


def seed_demo_store(store: VSSStore) -> VideoSearchIndex:
    """Populate SQLite store and vector index with cleaned smart-space demo videos."""
    raw_frames, _ = build_demo_video_dataset()
    splits, _ = run_cv_hygiene_pipeline(raw_frames, CVHygieneConfig(seed=42))
    all_frames = splits["train"] + splits["val"] + splits["test"]

    det = MockDetectorBackend(runtime_profile="tensorrt_fp16", seed=42)
    index = VideoSearchIndex()

    by_video = defaultdict(list)
    for f in all_frames:
        by_video[f.video_id].append(f)

    all_events = []
    for vid, v_frames in sorted(by_video.items()):
        tracker = ByteStyleTracker()
        tracked_pairs = []
        for f in sorted(v_frames, key=lambda x: x.timestamp_s):
            pred = det.predict(f)
            tracked_boxes = tracker.update(pred.boxes)
            tracked_pairs.append((f, tracked_boxes))
            index.add_frame(f, tracked_boxes)
        all_events.extend(extract_spatiotemporal_events(vid, tracked_pairs, WAREHOUSE_ZONES))

    store.upsert_frames(all_frames)
    store.upsert_events(all_events)
    store.upsert_benchmarks(run_mock_optimization_matrix(all_frames))
    return index


def create_app(
    db_path: Path = Path("outputs/visionforge.db"),
    auto_seed_demo: bool = True,
) -> FastAPI:
    """Create the VisionForge-VSS FastAPI application."""
    store = VSSStore(db_path)
    search_index = VideoSearchIndex()

    if not store.list_video_ids() and auto_seed_demo:
        search_index = seed_demo_store(store)
    else:
        for f in store.get_frames():
            search_index.add_frame(f, f.ground_truth_boxes)

    vlm = GroundedMockVLMBackend()
    app = FastAPI(title="VisionForge-VSS Smart Spaces API", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>VisionForge-VSS API</h1>")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/videos")
    def list_videos() -> list[dict[str, Any]]:
        out = []
        for vid in store.list_video_ids():
            frames = store.get_frames(vid)
            events = store.get_events(vid)
            alerts = [e for e in events if e.event_type in {"zone_intrusion", "ppe_violation"}]
            out.append(
                {
                    "video_id": vid,
                    "frame_count": len(frames),
                    "event_count": len(events),
                    "safety_alerts": len(alerts),
                    "duration_s": max((f.timestamp_s for f in frames), default=0.0),
                }
            )
        return out

    @app.get("/api/videos/{video_id}/events")
    def video_events(video_id: str) -> list[dict[str, Any]]:
        if video_id not in store.list_video_ids():
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found")
        return [e.model_dump() for e in store.get_events(video_id)]

    @app.get("/api/videos/{video_id}/summary")
    def video_summary(video_id: str) -> dict[str, Any]:
        if video_id not in store.list_video_ids():
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found")
        events = store.get_events(video_id)
        hits = search_index.search("safety warehouse forklift worker", top_k=5, video_id=video_id)
        return vlm.summarize(video_id, events, hits).model_dump()

    @app.get("/api/search")
    def search_videos(
        q: str = Query(..., min_length=1),
        video_id: str | None = Query(default=None),
        top_k: int = Query(default=5, ge=1, le=20),
    ) -> list[dict[str, Any]]:
        hits = search_index.search(q, top_k=top_k, video_id=video_id)
        return [h.model_dump() for h in hits]

    @app.get("/api/qa")
    def video_qa(
        video_id: str = Query(...),
        q: str = Query(..., min_length=1),
    ) -> dict[str, Any]:
        if video_id not in store.list_video_ids():
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found")
        hits = search_index.search(q, top_k=4, video_id=video_id)
        events = store.get_events(video_id)
        return vlm.answer_question(video_id, q, hits, events).model_dump()

    @app.get("/api/benchmarks")
    def list_benchmarks() -> list[dict[str, Any]]:
        return [b.model_dump() for b in store.list_benchmarks()]

    return app
