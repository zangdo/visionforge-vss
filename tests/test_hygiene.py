"""Tests for CV data hygiene: dHash dedup, bbox/license validation, & video anti-leakage."""

from visionforge.data import (
    CVHygieneConfig,
    build_demo_video_dataset,
    compute_dhash_from_grid,
    detect_video_leakage,
    hamming_distance_hex,
    run_cv_hygiene_pipeline,
)


def test_dhash_and_hamming_distance() -> None:
    grad_grid = [[float(c) for c in range(9)] for _ in range(8)]
    h1 = compute_dhash_from_grid(grad_grid)
    assert len(h1) == 16
    assert hamming_distance_hex(h1, h1) == 0
    assert hamming_distance_hex("0000000000000000", "000000000000000f") == 4


def test_demo_cv_hygiene_catches_all_planted_anomalies() -> None:
    frames, _ = build_demo_video_dataset()
    splits, report = run_cv_hygiene_pipeline(frames, CVHygieneConfig(seed=42))

    assert report.total_raw_frames == len(frames)
    assert report.dropped_license == 1
    assert report.dropped_invalid_bbox == 1
    assert report.dropped_duplicate_frame == 1
    assert report.total_kept_frames == len(frames) - 3

    # Verify zero video leakage across final splits
    all_assigned = splits["train"] + splits["val"] + splits["test"]
    assert detect_video_leakage(all_assigned) == set()
    assert "Zero Scene Leakage" in report.to_markdown()


def test_detect_video_leakage_catches_frame_level_split_bug() -> None:
    frames, _ = build_demo_video_dataset()
    clean = [f for f in frames if f.video_id == "warehouse_cam_01" and "dup" not in f.frame_id]
    leaked = [
        clean[0].model_copy(update={"split": "train"}),
        clean[1].model_copy(update={"split": "test"}),
    ]
    assert detect_video_leakage(leaked) == {"warehouse_cam_01"}
    splits, report = run_cv_hygiene_pipeline(
        leaked, CVHygieneConfig(enforce_video_level_split=True)
    )
    assert report.leakage_videos_detected == 1
    assert detect_video_leakage(splits["train"] + splits["val"] + splits["test"]) == set()
