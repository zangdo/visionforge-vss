"""Unified CLI for VisionForge-VSS."""

from collections import defaultdict
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from visionforge import __version__
from visionforge.backend.app import create_app, seed_demo_store
from visionforge.backend.store import VSSStore
from visionforge.data import (
    WAREHOUSE_ZONES,
    CVHygieneConfig,
    build_demo_video_dataset,
    run_cv_hygiene_pipeline,
)
from visionforge.optimization import (
    render_optimization_markdown,
    run_mock_optimization_matrix,
)
from visionforge.perception import (
    ByteStyleTracker,
    MockDetectorBackend,
    VideoSearchIndex,
    evaluate_retrieval,
    extract_spatiotemporal_events,
)
from visionforge.vlm import GroundedMockVLMBackend, evaluate_video_qa

app = typer.Typer(
    name="visionforge",
    help="Real-Time Video Search, Summarization, QA & TensorRT Profiling CLI.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Print VisionForge-VSS version."""
    console.print(f"visionforge-vss [bold green]{__version__}[/bold green]")


@app.command()
def audit(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for CV audit reports."),
    ] = Path("outputs/audit"),
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Run CV data quality audit (dHash dedup, bbox/license checks, anti-leakage split)."""
    frames, _ = build_demo_video_dataset()
    _, report = run_cv_hygiene_pipeline(frames, CVHygieneConfig(seed=seed))

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "cv_audit_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    (output_dir / "cv_audit_report.md").write_text(report.to_markdown(), encoding="utf-8")

    table = Table(title="VisionForge-VSS CV Data Quality & Anti-Leakage Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right", style="bold")
    table.add_row("Total raw frames", str(report.total_raw_frames))
    table.add_row("Dropped: license policy", str(report.dropped_license))
    table.add_row("Dropped: invalid bbox/label", str(report.dropped_invalid_bbox))
    table.add_row("Dropped: dHash near-duplicate", str(report.dropped_duplicate_frame))
    table.add_row("Scene leakage videos fixed", str(report.leakage_videos_detected))
    table.add_row("Total kept frames", f"[green]{report.total_kept_frames}[/green]")
    console.print(table)


@app.command("eval-vss")
def eval_vss(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for VSS benchmark outputs."),
    ] = Path("outputs/eval"),
    runtime: Annotated[
        str,
        typer.Option("--runtime", "-r", help="Detector runtime profile."),
    ] = "tensorrt_fp16",
) -> None:
    """Evaluate end-to-end Detection + Tracking + Video Retrieval + Temporal Video QA."""
    raw_frames, qa_samples = build_demo_video_dataset()
    splits, _ = run_cv_hygiene_pipeline(raw_frames, CVHygieneConfig(seed=42))
    frames = splits["train"] + splits["val"] + splits["test"]

    det = MockDetectorBackend(runtime_profile=runtime, seed=42)
    index = VideoSearchIndex()
    by_video = defaultdict(list)
    for f in frames:
        by_video[f.video_id].append(f)

    events_by_vid = {}
    for vid, v_frames in by_video.items():
        tracker = ByteStyleTracker()
        pairs = []
        for f in sorted(v_frames, key=lambda x: x.timestamp_s):
            tracked = tracker.update(det.predict(f).boxes)
            pairs.append((f, tracked))
            index.add_frame(f, tracked)
        events_by_vid[vid] = extract_spatiotemporal_events(vid, pairs, WAREHOUSE_ZONES)

    ret_metrics = evaluate_retrieval(index, qa_samples)
    vlm = GroundedMockVLMBackend()
    qa_preds = [
        vlm.answer_question(
            q.video_id,
            q.question,
            index.search(q.question, top_k=4, video_id=q.video_id),
            events_by_vid.get(q.video_id, []),
        )
        for q in qa_samples
    ]
    qa_metrics = evaluate_video_qa(qa_samples, qa_preds)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "retrieval_metrics.json").write_text(
        ret_metrics.model_dump_json(indent=2), encoding="utf-8"
    )
    (output_dir / "qa_metrics.json").write_text(
        qa_metrics.model_dump_json(indent=2), encoding="utf-8"
    )

    table = Table(title=f"VisionForge-VSS End-to-End Evaluation ({runtime})")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", justify="right", style="green")
    table.add_row("Retrieval Recall@1", f"{ret_metrics.recall_at_1 * 100:.1f}%")
    table.add_row("Retrieval Recall@5", f"{ret_metrics.recall_at_5 * 100:.1f}%")
    table.add_row("Retrieval MRR", f"{ret_metrics.mrr:.3f}")
    table.add_row("Video QA Keyword Recall", f"{qa_metrics.mean_keyword_recall * 100:.1f}%")
    table.add_row("Video QA Mean tIoU", f"{qa_metrics.mean_temporal_iou:.3f}")
    table.add_row("Video QA tIoU@0.5", f"{qa_metrics.tiou_at_05 * 100:.1f}%")
    console.print(table)


@app.command()
def profile(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory to write optimization reports."),
    ] = Path("outputs/profile"),
    batch_size: Annotated[int, typer.Option("--batch-size", "-b")] = 1,
) -> None:
    """Profile PyTorch FP32/FP16 vs. ONNX FP16 vs. TensorRT FP16/INT8 (FPS vs. mAP@0.5)."""
    raw_frames, _ = build_demo_video_dataset()
    splits, _ = run_cv_hygiene_pipeline(raw_frames, CVHygieneConfig(seed=42))
    frames = splits["train"] + splits["val"] + splits["test"]

    results = run_mock_optimization_matrix(frames, batch_size=batch_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    md = render_optimization_markdown(results)
    (output_dir / "optimization_report.md").write_text(md, encoding="utf-8")

    table = Table(title=f"TensorRT / ONNX / PyTorch Optimization Profile (BS={batch_size})")
    table.add_column("Runtime", style="cyan")
    table.add_column("Precision")
    table.add_column("P50 (ms)", justify="right")
    table.add_column("FPS", justify="right", style="green")
    table.add_column("Speedup", justify="right")
    table.add_column("mAP@0.5", justify="right")
    table.add_column("VRAM (GB)", justify="right")
    table.add_column("Pareto", justify="center")
    for r in results:
        table.add_row(
            r.runtime_name,
            r.precision,
            f"{r.p50_latency_ms:.2f}",
            f"{r.fps:.1f}",
            f"{r.speedup_vs_fp32:.2f}x",
            f"{r.map50 * 100:.1f}%",
            f"{r.peak_vram_gb:.2f}" if r.peak_vram_gb is not None else "-",
            "[green]YES[/green]" if r.is_pareto_optimal else "-",
        )
    console.print(table)


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p")] = 8081,
    db_path: Annotated[Path, typer.Option("--db-path")] = Path("outputs/visionforge.db"),
) -> None:
    """Launch the FastAPI Smart-Spaces Video Search & TensorRT Profiling Dashboard."""
    import uvicorn

    store = VSSStore(db_path)
    if not store.list_video_ids():
        seed_demo_store(store)
    api = create_app(db_path=db_path, auto_seed_demo=True)
    console.print(
        f"Serving VisionForge-VSS Dashboard at [bold green]http://{host}:{port}[/bold green]"
    )
    uvicorn.run(api, host=host, port=port)


if __name__ == "__main__":
    app()
