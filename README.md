# VisionForge-VSS

**Real-Time Video Search, Summarization, Spatial QA & TensorRT GPU Profiling Platform for Smart Spaces and Physical AI**

VisionForge-VSS is an end-to-end Computer Vision & Video Understanding systems platform built for industrial smart-space monitoring (warehouses, assembly bays, loading docks). It combines real-time multi-object perception, semantic video retrieval, grounded VLM summarization/QA, and GPU inference optimization (`PyTorch → ONNX Runtime → TensorRT FP16/INT8`).

## Architecture

```text
Video Stream / Frames
   │
   ├─► [1. CV Data Hygiene & Anti-Leakage]  dHash perceptual dedup · BBox/license check · Video-level split
   │
   ├─► [2. Real-Time Perception]            YOLO11 / RT-DETR (PyTorch / ONNX / TensorRT FP16-INT8)
   │                                        + ByteTrack-style 2-stage MOT + Zone Intrusion & PPE Event Engine
   │
   ├─► [3. Multimodal Video Retrieval]      SigLIP / CLIP keyframe embeddings + Cosine Vector Search (Recall@K, MRR)
   │
   ├─► [4. Grounded VLM Summarize & QA]     Qwen2.5-VL-3B-Instruct grounded in tracked events & keyframes (tIoU)
   │
   └─► [5. Systems Layer & Dashboard]       FastAPI + SQLite + Interactive Search / Timeline / TensorRT Pareto UI
```

## Key Engineering Highlights

1. **CV Data Quality & Scene Anti-Leakage:** 64-bit `dHash` perceptual near-duplicate frame filtering, bounding-box/label validation, license auditing, and strict **video-level splitting** preventing adjacent-frame leakage between train and test splits.
2. **Real-Time Multi-Object Perception & Evaluation:** Exact 101-point COCO `mAP@0.5` computation, two-stage ByteTrack-inspired tracker (high-confidence association + low-confidence occlusion recovery), and spatiotemporal zone-intrusion/PPE safety event merging.
3. **Multimodal Video Search & Temporal Grounding:** Semantic video search benchmarked with `Recall@1`, `Recall@5`, `MRR`, and grounded Video QA scored with 1D **Temporal IoU (`tIoU`, `tIoU@0.5`)**.
4. **GPU Inference Optimization (`T4 / L4 / A100`):** Automated `PyTorch FP32/FP16 → ONNX Runtime → TensorRT FP16/INT8` profiling comparing `P50/P95 ms`, `FPS`, `Speedup`, `Peak VRAM`, and `ΔmAP@0.5` on a live **Pareto Frontier**.

## Repository Structure

```text
visionforge-vss/
├── configs/                 # Pipeline & TensorRT/ONNX benchmark YAML configs
├── src/visionforge/
│   ├── data/                # Schemas, smart-space fixtures, dHash dedup, anti-leakage hygiene
│   ├── perception/          # Detector/mAP@0.5, ByteTrack-style MOT, zone events, SigLIP retriever
│   ├── vlm/                 # Qwen2.5-VL-3B & grounded summarizer/QA + Temporal IoU evaluator
│   ├── optimization/        # PyTorch/ONNX/TensorRT export & FPS-vs-mAP Pareto profiler
│   ├── backend/             # SQLite + FastAPI REST API + Interactive Web Dashboard
│   └── cli.py               # Unified CLI (`visionforge audit|eval-vss|profile|serve`)
├── notebooks/               # Colab GPU Runner (T4 16GB / L4 24GB / A100 40GB)
├── Dockerfile               # Containerized FastAPI + Dashboard server
└── tests/                   # Unit & API integration tests (pytest + GitHub Actions CI)
```

## Quickstart (Local CPU)

```bash
uv sync --extra dev --extra serve
uv run pytest

# 1. CV Data Quality & Anti-Leakage Audit
uv run visionforge audit

# 2. End-to-End Video Retrieval & Temporal QA Benchmark
uv run visionforge eval-vss

# 3. PyTorch vs. ONNX vs. TensorRT Optimization Profile
uv run visionforge profile

# 4. Launch Interactive Video Search & TensorRT Pareto Dashboard
uv run visionforge serve --port 8081
```

## GPU Benchmarking on Colab (T4 / L4 / A100)

Open [`notebooks/colab_vss_runner.ipynb`](notebooks/colab_vss_runner.ipynb) in Google Colab to export real `YOLO11s` TensorRT FP16/INT8 engines, benchmark GPU latency/VRAM, run `SigLIP` + `Qwen2.5-VL-3B`, and download lightweight JSON/Markdown reports.
