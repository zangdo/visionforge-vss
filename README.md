# VisionForge-VSS

**Real-Time Video Search, Summarization, Spatial QA & TensorRT GPU Profiling Platform for Smart Spaces and Physical AI**

[![CI](https://github.com/zangdo/visionforge-vss/actions/workflows/ci.yml/badge.svg)](https://github.com/zangdo/visionforge-vss/actions/workflows/ci.yml)

VisionForge-VSS is an end-to-end Computer Vision & Video Understanding systems platform built for smart-space and industrial monitoring. It pairs real-time multi-object perception (`YOLO11 / RT-DETR` + ByteTrack-style MOT + zone rules), multimodal video retrieval (`SigLIP`), monocular depth (`Depth-Anything-V2`), and grounded VLM QA (`Qwen2.5-VL`) with **PyTorch → ONNX → TensorRT** GPU inference profiling.

> **Full Technical Report (with real NVIDIA Tesla T4 GPU benchmarks & bottleneck analysis):** [`docs/REPORT.md`](docs/REPORT.md)

---

## Real GPU Benchmark Results (NVIDIA Tesla T4 16GB)

### 1. Detector Runtime Optimization (`YOLO11s` @ `640×640`)

| Runtime | Batch | P50 (ms) | P95 (ms) | FPS | Speedup vs FP32 | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | 1 | 11.17 | 12.93 | 89.3 | 1.00× | 0.163 GB |
| `pytorch_fp16` | 1 | 12.20 | 12.84 | 82.3 | 0.92× | 0.141 GB |
| `onnx_fp16` | 1 | 11.39 | 12.46 | 87.2 | 0.98× | 0.129 GB |
| **`tensorrt_fp16`** | **1** | **4.78** | **5.25** | **208.9** | **2.34×** | **0.134 GB** |
| `pytorch_fp16_bs4` | 4 | 20.19 | 21.31 | 197.7 | 2.21× | 0.132 GB |

### 2. Multi-Stage Physical AI Pipeline Profile (Tesla T4, Combined Peak VRAM = `6.84 GB`)

| Stage | Model | Latency | Throughput | Peak VRAM |
|---|---|---:|---:|---:|
| **Detection** | `YOLO11s` (`TensorRT FP16`) | **4.78 ms** | **208.9 FPS** | 0.134 GB |
| **Video Retrieval** | `ViT-B-16-SigLIP` (`BS=8`) | 115.92 ms/batch | **69.0 FPS** | 0.521 GB |
| **Monocular Depth** | `Depth-Anything-V2-Small` | 156.03 ms/frame | **6.4 FPS** | 0.444 GB |
| **Grounded VLM QA** | `Qwen2.5-VL-3B-Instruct` (`4-bit`) | 10,204.2 ms/query | **4.3 tok/s** | 5.741 GB |

### Key Systems Insights
- **TensorRT Layer Fusion Wins Big at `BS=1`:** `tensorrt_fp16 (BS=1)` achieves **`2.34×` speedup** over PyTorch FP32, cuts P95 tail latency by **`59.4%`**, and beats `pytorch_fp16 (BS=4)` on **both** latency (`4.22×` faster) and throughput (`208.9` vs. `197.7 FPS`).
- **`2,130×` Stage Latency Gap Justifies Cascaded VSS Architecture:** High-FPS TensorRT detection (`4.8 ms`) + SigLIP indexing (`14.5 ms/frame`) filter video streams before invoking `Qwen2.5-VL-3B` (`10.2 s`), enabling ~6–7 real-time 30 FPS camera streams on a single 16 GB T4 GPU.

---

## Architecture & Repository Structure

```text
visionforge-vss/
├── configs/                 # Standard & A100-80GB multi-backbone TensorRT/VLM configs
├── docs/REPORT.md           # Full technical report with real Tesla T4 benchmarks & analysis
├── src/visionforge/
│   ├── data/                # Schemas, dHash near-duplicate frame dedup, bbox/license & video anti-leakage audit
│   ├── perception/          # Detector/101-pt mAP@0.5, ByteTrack-style 2-stage MOT, zone events, SigLIP retriever
│   ├── vlm/                 # Qwen2.5-VL-3B/7B & grounded summarizer/QA + 1D Temporal IoU (tIoU) evaluator
│   ├── optimization/        # PyTorch/ONNX/TensorRT exporter, GPU tier auto-scaler & Pareto profiler
│   ├── backend/             # SQLite + FastAPI REST API + Interactive Search / Timeline / Pareto Dashboard
│   └── cli.py               # Unified CLI (`visionforge audit|eval-vss|profile|serve`)
├── notebooks/               # Auto-scaled Colab GPU Runner (T4 16GB / L4 24GB / A100 40GB & 80GB)
├── Dockerfile               # Containerized FastAPI + Dashboard server
└── tests/                   # 12 unit & integration tests (pytest + GitHub Actions CI)
```

## Quickstart (Local CPU)

```bash
uv sync --extra dev --extra serve
uv run pytest

uv run visionforge audit
uv run visionforge eval-vss
uv run visionforge profile
uv run visionforge serve --port 8081
```
