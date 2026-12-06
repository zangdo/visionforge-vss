"""Tests for IoU, mAP@0.5, ByteTrack-style MOT tracker, zone events, and video retrieval."""

from visionforge.data import (
    WAREHOUSE_ZONES,
    BoundingBox,
    CVHygieneConfig,
    build_demo_video_dataset,
    run_cv_hygiene_pipeline,
)
from visionforge.perception import (
    ByteStyleTracker,
    MockDetectorBackend,
    VideoSearchIndex,
    compute_iou,
    compute_map50,
    evaluate_detector,
    evaluate_retrieval,
    extract_spatiotemporal_events,
)


def test_iou_and_exact_map50() -> None:
    a = BoundingBox(x1=0, y1=0, x2=100, y2=100, label="person", confidence=0.95)
    b = BoundingBox(x1=50, y1=0, x2=150, y2=100, label="person", confidence=0.9)
    assert abs(compute_iou(a, a) - 1.0) < 1e-6
    # Intersection = 50*100=5000, Union = 10000+10000-5000=15000 -> 1/3
    assert abs(compute_iou(a, b) - (1.0 / 3.0)) < 1e-6

    rep = compute_map50({"f1": [a]}, {"f1": [a]})
    assert rep.map50 == 1.0
    assert rep.per_class_ap50["person"] == 1.0


def test_two_stage_tracker_recovers_low_conf_detection_and_extracts_zone_events() -> None:
    tracker = ByteStyleTracker(conf_high=0.50, conf_low=0.15, iou_threshold=0.25)

    # Frame 1: high-confidence detection
    f1_tracks = tracker.update(
        [BoundingBox(x1=520, y1=260, x2=610, y2=500, label="person_no_helmet", confidence=0.90)]
    )
    assert len(f1_tracks) == 1
    tid = f1_tracks[0].track_id

    # Frame 2: occluded/blurry low-confidence detection -> should keep same track_id!
    f2_tracks = tracker.update(
        [BoundingBox(x1=535, y1=265, x2=625, y2=505, label="person_no_helmet", confidence=0.22)]
    )
    assert len(f2_tracks) == 1
    assert f2_tracks[0].track_id == tid

    # Run full warehouse_cam_01 clip through tracker + zone intrusion engine
    raw_frames, _ = build_demo_video_dataset()
    splits, _ = run_cv_hygiene_pipeline(raw_frames, CVHygieneConfig(seed=42))
    all_frames = splits["train"] + splits["val"] + splits["test"]
    cam1 = [f for f in all_frames if f.video_id == "warehouse_cam_01"]

    tr = ByteStyleTracker()
    pairs = [(f, tr.update(f.ground_truth_boxes)) for f in cam1]
    events = extract_spatiotemporal_events("warehouse_cam_01", pairs, WAREHOUSE_ZONES)
    event_types = {e.event_type for e in events}
    assert "zone_intrusion" in event_types
    assert "ppe_violation" in event_types


def test_detector_eval_and_video_retrieval_metrics() -> None:
    raw_frames, qa_samples = build_demo_video_dataset()
    splits, _ = run_cv_hygiene_pipeline(raw_frames, CVHygieneConfig(seed=42))
    frames = splits["train"] + splits["val"] + splits["test"]

    det = MockDetectorBackend(runtime_profile="tensorrt_fp16", seed=42)
    map_rep = evaluate_detector(det, frames)
    assert map_rep.map50 >= 0.85

    index = VideoSearchIndex()
    for f in frames:
        index.add_frame(f, f.ground_truth_boxes)

    metrics = evaluate_retrieval(index, qa_samples)
    assert metrics.total_queries == len(qa_samples)
    assert metrics.recall_at_5 == 1.0
    assert metrics.mrr >= 0.5
