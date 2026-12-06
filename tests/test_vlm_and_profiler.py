"""Tests for grounded VLM Video QA, Temporal IoU, and TensorRT Pareto optimization."""

from collections import defaultdict

from visionforge.data import (
    WAREHOUSE_ZONES,
    CVHygieneConfig,
    build_demo_video_dataset,
    run_cv_hygiene_pipeline,
)
from visionforge.optimization import (
    detect_gpu_tier,
    recommended_gpu_workload,
    render_optimization_markdown,
    run_mock_optimization_matrix,
)
from visionforge.perception import (
    ByteStyleTracker,
    VideoSearchIndex,
    extract_spatiotemporal_events,
)
from visionforge.vlm import (
    GroundedMockVLMBackend,
    compute_temporal_iou,
    evaluate_video_qa,
)


def test_temporal_iou_exact_cases() -> None:
    assert compute_temporal_iou(4.0, 6.0, 4.0, 6.0) == 1.0
    assert compute_temporal_iou(0.0, 2.0, 5.0, 7.0) == 0.0
    # [4, 8] vs [6, 10] -> inter=2, union=6 -> 0.3333
    assert abs(compute_temporal_iou(4.0, 8.0, 6.0, 10.0) - (1.0 / 3.0)) < 1e-3


def test_grounded_vlm_summarization_and_video_qa() -> None:
    raw_frames, qa_samples = build_demo_video_dataset()
    splits, _ = run_cv_hygiene_pipeline(raw_frames, CVHygieneConfig(seed=42))
    frames = splits["train"] + splits["val"] + splits["test"]

    index = VideoSearchIndex()
    by_video = defaultdict(list)
    for f in frames:
        by_video[f.video_id].append(f)
        index.add_frame(f, f.ground_truth_boxes)

    events_by_vid = {}
    for vid, v_frames in by_video.items():
        tr = ByteStyleTracker()
        pairs = [(f, tr.update(f.ground_truth_boxes)) for f in v_frames]
        events_by_vid[vid] = extract_spatiotemporal_events(vid, pairs, WAREHOUSE_ZONES)

    vlm = GroundedMockVLMBackend()
    summary = vlm.summarize(
        "warehouse_cam_01",
        events_by_vid["warehouse_cam_01"],
        index.search("forklift lane", top_k=3, video_id="warehouse_cam_01"),
    )
    assert summary.safety_alert_count >= 1

    preds = [
        vlm.answer_question(
            q.video_id,
            q.question,
            index.search(q.question, top_k=3, video_id=q.video_id),
            events_by_vid[q.video_id],
        )
        for q in qa_samples
    ]
    qa_metrics = evaluate_video_qa(qa_samples, preds)
    assert qa_metrics.mean_keyword_recall >= 0.8
    assert qa_metrics.mean_temporal_iou >= 0.7


def test_tensorrt_optimization_matrix_and_pareto_report() -> None:
    raw_frames, _ = build_demo_video_dataset()
    splits, _ = run_cv_hygiene_pipeline(raw_frames, CVHygieneConfig(seed=42))
    frames = splits["train"] + splits["val"] + splits["test"]

    results = run_mock_optimization_matrix(frames, batch_size=1)
    by_name = {r.runtime_name: r for r in results}
    assert by_name["tensorrt_int8"].fps > by_name["tensorrt_fp16"].fps > by_name["pytorch_fp32"].fps
    assert by_name["tensorrt_int8"].speedup_vs_fp32 > 3.0
    assert any(r.is_pareto_optimal for r in results)

    md = render_optimization_markdown(results)
    assert "tensorrt_fp16" in md
    assert "Pareto" in md


def test_gpu_tier_workload_scaling_a100_80gb_to_t4() -> None:
    assert detect_gpu_tier(79.3) == "A100-80GB"
    assert detect_gpu_tier(39.5) == "A100-40GB"
    assert detect_gpu_tier(22.5) == "L4-24GB"
    assert detect_gpu_tier(15.0) == "T4-16GB"

    a100_80 = recommended_gpu_workload(79.3)
    assert "yolo11x.pt" in a100_80["detectors"]
    assert "rtdetr-l.pt" in a100_80["detectors"]
    assert "Qwen/Qwen2.5-VL-7B-Instruct" in a100_80["vlm_models"]
    assert a100_80["vlm_4bit"] is False

    t4 = recommended_gpu_workload(15.0)
    assert t4["vlm_4bit"] is True
    assert t4["batch_sizes"] == [1, 4]
