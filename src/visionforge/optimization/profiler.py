"""PyTorch -> ONNX -> TensorRT (FP16/INT8) export and FPS-vs-mAP Pareto profiler."""

from __future__ import annotations

import math
from pathlib import Path

from pydantic import BaseModel

from visionforge.data.schema import FrameRecord
from visionforge.perception.detector import MockDetectorBackend, evaluate_detector


class RuntimeBenchmarkResult(BaseModel):
    """Single inference runtime profiling record (precision, FPS, latency, VRAM, mAP@0.5)."""

    runtime_name: str
    backend: str
    precision: str
    batch_size: int = 1
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    fps: float
    speedup_vs_fp32: float = 1.0
    map50: float
    map50_drop: float = 0.0
    peak_vram_gb: float | None = None
    is_pareto_optimal: bool = False


def detect_gpu_tier(total_vram_gb: float) -> str:
    """Classify NVIDIA GPU VRAM into T4-16GB, L4-24GB, A100-40GB, or A100-80GB."""
    if total_vram_gb >= 70.0:
        return "A100-80GB"
    if total_vram_gb >= 35.0:
        return "A100-40GB"
    if total_vram_gb >= 20.0:
        return "L4-24GB"
    return "T4-16GB"


def recommended_gpu_workload(total_vram_gb: float) -> dict[str, object]:
    """Return recommended heavy/light VisionForge models & batch sizes for the detected GPU."""
    tier = detect_gpu_tier(total_vram_gb)
    if tier == "A100-80GB":
        return {
            "tier": tier,
            "detectors": ["yolo11s.pt", "yolo11x.pt", "rtdetr-l.pt"],
            "batch_sizes": [1, 8, 32],
            "siglip_model": "ViT-SO400M-14-SigLIP-384",
            "depth_model": "depth-anything/Depth-Anything-V2-Large-hf",
            "vlm_models": ["Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"],
            "vlm_4bit": False,
        }
    if tier == "A100-40GB":
        return {
            "tier": tier,
            "detectors": ["yolo11s.pt", "yolo11x.pt", "rtdetr-l.pt"],
            "batch_sizes": [1, 8, 16],
            "siglip_model": "ViT-SO400M-14-SigLIP-384",
            "depth_model": "depth-anything/Depth-Anything-V2-Base-hf",
            "vlm_models": ["Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"],
            "vlm_4bit": False,
        }
    if tier == "L4-24GB":
        return {
            "tier": tier,
            "detectors": ["yolo11s.pt", "rtdetr-l.pt"],
            "batch_sizes": [1, 4, 16],
            "siglip_model": "ViT-B-16-SigLIP",
            "depth_model": "depth-anything/Depth-Anything-V2-Small-hf",
            "vlm_models": ["Qwen/Qwen2.5-VL-3B-Instruct"],
            "vlm_4bit": False,
        }
    return {
        "tier": tier,
        "detectors": ["yolo11s.pt"],
        "batch_sizes": [1, 4],
        "siglip_model": "ViT-B-16-SigLIP",
        "depth_model": "depth-anything/Depth-Anything-V2-Small-hf",
        "vlm_models": ["Qwen/Qwen2.5-VL-3B-Instruct"],
        "vlm_4bit": True,
    }


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil((pct / 100.0) * len(s)) - 1))
    return s[idx]


def export_ultralytics_model(
    model_path: str = "yolo11s.pt",
    *,
    export_format: str = "engine",
    half: bool = True,
    int8: bool = False,
    imgsz: int = 640,
) -> Path:
    """Export YOLO/RT-DETR to ONNX or TensorRT FP16/INT8 engine on Colab GPU."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics not installed. Run: pip install -e '.[vision]'") from exc

    model = YOLO(model_path)
    exported = model.export(
        format=export_format,
        imgsz=imgsz,
        half=half and not int8,
        int8=int8,
        simplify=(export_format == "onnx"),
    )
    return Path(str(exported))


def mark_pareto_runtimes(
    results: list[RuntimeBenchmarkResult],
) -> list[RuntimeBenchmarkResult]:
    """Flag runtimes that are Pareto-optimal on (map50 ↑, fps ↑)."""
    marked: list[RuntimeBenchmarkResult] = []
    for i, r in enumerate(results):
        dominated = False
        for j, other in enumerate(results):
            if i == j:
                continue
            ge_acc = other.map50 >= r.map50
            ge_fps = other.fps >= r.fps
            strict = other.map50 > r.map50 or other.fps > r.fps
            if ge_acc and ge_fps and strict:
                dominated = True
                break
        marked.append(r.model_copy(update={"is_pareto_optimal": not dominated}))
    return marked


def run_mock_optimization_matrix(
    frames: list[FrameRecord],
    *,
    batch_size: int = 1,
    seed: int = 42,
) -> list[RuntimeBenchmarkResult]:
    """Benchmark simulated PyTorch/ONNX/TensorRT FP32/FP16/INT8 runtimes locally."""
    specs = [
        ("pytorch_fp32", "pytorch", "fp32", 1.85),
        ("pytorch_fp16", "pytorch", "fp16", 1.15),
        ("onnx_fp16", "onnxruntime", "fp16", 0.98),
        ("tensorrt_fp16", "tensorrt", "fp16", 0.76),
        ("tensorrt_int8", "tensorrt", "int8", 0.54),
    ]
    raw_results: list[RuntimeBenchmarkResult] = []

    for idx, (name, backend, precision, vram_gb) in enumerate(specs):
        det = MockDetectorBackend(runtime_profile=name, seed=seed + idx)
        latencies = [det.predict(f).latency_ms for f in frames]
        map_rep = evaluate_detector(MockDetectorBackend(runtime_profile=name, seed=seed), frames)
        mean_lat = sum(latencies) / len(latencies) if latencies else 1.0
        fps = (1000.0 * batch_size) / max(mean_lat, 0.01)

        raw_results.append(
            RuntimeBenchmarkResult(
                runtime_name=name,
                backend=backend,
                precision=precision,
                batch_size=batch_size,
                mean_latency_ms=round(mean_lat, 2),
                p50_latency_ms=round(_percentile(latencies, 50), 2),
                p95_latency_ms=round(_percentile(latencies, 95), 2),
                fps=round(fps, 1),
                map50=map_rep.map50,
                peak_vram_gb=vram_gb,
            )
        )

    baseline = raw_results[0]
    enriched: list[RuntimeBenchmarkResult] = []
    for r in raw_results:
        speedup = round(r.fps / max(baseline.fps, 1e-6), 2)
        map_drop = round(baseline.map50 - r.map50, 4)
        enriched.append(r.model_copy(update={"speedup_vs_fp32": speedup, "map50_drop": map_drop}))

    return mark_pareto_runtimes(enriched)


def render_optimization_markdown(results: list[RuntimeBenchmarkResult]) -> str:
    """Render a clean Markdown comparison table for README / technical report."""
    ranked = mark_pareto_runtimes(results)
    lines = [
        "# VisionForge-VSS — TensorRT / ONNX / PyTorch Optimization Report",
        "",
        "| Runtime | Precision | Latency P50 (ms) | P95 (ms) | FPS | Speedup | "
        "mAP@0.5 | ΔmAP | Peak VRAM (GB) | Pareto |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in ranked:
        vram = f"{r.peak_vram_gb:.2f}" if r.peak_vram_gb is not None else "-"
        pareto = "YES" if r.is_pareto_optimal else ""
        lines.append(
            f"| `{r.runtime_name}` | `{r.precision}` | {r.p50_latency_ms:.2f} | "
            f"{r.p95_latency_ms:.2f} | {r.fps:.1f} | {r.speedup_vs_fp32:.2f}x | "
            f"{r.map50 * 100:.1f}% | {r.map50_drop * 100:+.1f}% | {vram} | {pareto} |"
        )
    return "\n".join(lines) + "\n"
