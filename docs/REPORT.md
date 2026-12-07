# VisionForge-VSS Technical Report
## Real-Time Video Search, Summarization, Physical AI Perception & TensorRT GPU Profiling on NVIDIA Tesla T4

**Hardware:** NVIDIA Tesla T4 (16 GB GDDR6, Turing SM 7.5, TensorRT FP16)  
**Perception Stack:** `YOLO11s` (`640×640`), ByteTrack-style 2-stage MOT + Zone Engine, `ViT-B-16-SigLIP` (`webli`), `Depth-Anything-V2-Small`, `Qwen/Qwen2.5-VL-3B-Instruct` (4-bit NF4)

---

## 1. Executive Summary

VisionForge-VSS investigates the systems architecture and GPU inference trade-offs required to deploy a **Smart-Spaces Video Search, Summarization & Spatial QA (VSS)** pipeline on budget edge/datacenter GPUs (NVIDIA Tesla T4 16 GB, with automated workload scaling up to L4 24 GB and A100 80 GB).

### Headline Findings (Measured on NVIDIA Tesla T4)
1. **TensorRT FP16 Delivers `2.34×` Real Speedup Over PyTorch FP32 (and `2.54×` Over PyTorch FP16) at `BS=1`:**  
   Compiling `YOLO11s` (`640×640`) to a TensorRT FP16 engine reduced P50 latency from `11.17 ms` (`89.3 FPS`) to **`4.78 ms` (`208.9 FPS`)**, reduced P95 tail latency by **`59.4%`** (`12.93 ms → 5.25 ms`), and lowered peak VRAM by **`17.8%`** (`0.163 GB → 0.134 GB`).
2. **TensorRT `BS=1` Beats PyTorch FP16 `BS=4` on Both Latency and Throughput:**  
   `tensorrt_fp16 (BS=1)` reached **`208.9 FPS` at `4.78 ms` P50**, outperforming `pytorch_fp16 (BS=4)` (`197.7 FPS` at `20.19 ms` P50) with **`4.22×` lower latency** and higher throughput simultaneously.
3. **Why Multi-Stage Filtering Is Mandatory — A `2,130×` Latency Gap Across Stages:**  
   End-to-end profiling revealed a **`2,130×`** latency gap between always-on TensorRT Detection (**`4.78 ms`**, `208.9 FPS`), batched SigLIP keyframe indexing (**`14.5 ms/frame`**, `69.0 FPS`), eager Monocular Depth (**`156.0 ms`**, `6.4 FPS`), and 4-bit VLM grounded QA (**`10,204 ms`**, `4.3 tok/s`). This quantitatively justifies decoupling high-FPS edge perception from event-triggered VLM reasoning.
4. **Full 4-Model Physical AI Stack Fits Inside `6.85 GB` Combined VRAM:**  
   `YOLO11s TRT` (`0.134 GB`) + `SigLIP` (`0.521 GB`) + `Depth-Anything-V2-Small` (`0.444 GB`) + `Qwen2.5-VL-3B 4-bit` (`5.741 GB`) consume **`6.84 GB` total**, leaving `>9 GB` headroom on a single 16 GB T4 GPU for multi-stream video buffers and KV cache.

---

## 2. Detector Runtime Optimization Benchmark (`YOLO11s` @ `640×640`, Tesla T4)

Every runtime was warmed up for 10 iterations and timed over 60 synchronous GPU iterations (`torch.cuda.synchronize()`) for `BS=1` (25 iterations for `BS=4`):

| Model | Runtime | Batch | Mean (ms) | P50 (ms) | P95 (ms) | FPS | Speedup vs FP32 | Peak VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `yolo11s` | `pytorch_fp32` | 1 | 11.20 | 11.17 | 12.93 | 89.3 | 1.00× | 0.163 |
| `yolo11s` | `pytorch_fp16` | 1 | 12.15 | 12.20 | 12.84 | 82.3 | **0.92×** | 0.141 |
| `yolo11s` | `onnx_fp16` | 1 | 11.46 | 11.39 | 12.46 | 87.2 | 0.98× | 0.129 |
| **`yolo11s`** | **`tensorrt_fp16`** | **1** | **4.79** | **4.78** | **5.25** | **208.9** | **2.34×** | **0.134** |
| `yolo11s` | `pytorch_fp16_bs4` | 4 | 20.24 | 20.19 | 21.31 | 197.7 | 2.21× | 0.132 |

### Systems Root-Cause Analysis of Runtime Behavior
1. **Why `pytorch_fp16 (BS=1)` Regressed Below `pytorch_fp32` (`12.15 ms` vs. `11.20 ms`):**  
   At `BS=1`, a compact CNN like `YOLO11s` is heavily **CPU kernel-launch bound**. Eager PyTorch dispatches hundreds of small CUDA kernels plus FP32↔FP16 cast operations whose launch overhead exceeds Turing Tensor Core savings at batch size 1.
2. **Why `onnx_fp16 (BS=1)` Showed Only Marginal Gain (`11.46 ms`, `87.2 FPS`):**  
   Without aggressive hardware-specific graph fusion and TensorRT execution provider compilation, ONNX Runtime still incurs significant operator-dispatch overhead at `BS=1`.
3. **Why `tensorrt_fp16 (BS=1)` Delivered `2.34×` Speedup (`4.78 ms`, `208.9 FPS`) and `59.4%` Tighter Tail Latency:**  
   TensorRT compiles the entire graph into fused Turing Tensor Core kernels (`Conv + BatchNorm + SiLU` fusion, memory-layout optimization, and static workspace allocation), eliminating per-layer dispatch overhead. At `208.9 FPS`, a single T4 sustains **~6–7 real-time 30 FPS camera streams** for object detection.

---

## 3. Multi-Stage Physical AI Perception & VLM Profiling (Tesla T4)

| Pipeline Stage | Model | Precision / Batch | Latency | Throughput | Peak VRAM | Deployment Role |
|---|---|---|---:|---:|---:|---|
| **Stage 1: Detection** | `YOLO11s` | TensorRT FP16, `BS=1` | **4.78 ms** (P50) | **208.9 FPS** | 0.134 GB | Always-on real-time perception |
| **Stage 2: Retrieval** | `ViT-B-16-SigLIP` | FP16, `BS=8` | 115.92 ms/batch (`14.5 ms/f`) | **69.0 FPS** | 0.521 GB | Keyframe semantic indexing (1–2 FPS) |
| **Stage 2b: Depth** | `Depth-Anything-V2-Small` | Eager PyTorch, `BS=1` | 156.03 ms/frame | **6.4 FPS** | 0.444 GB | Event-triggered spatial distance estimation |
| **Stage 3: VLM QA** | `Qwen2.5-VL-3B-Instruct` | 4-bit NF4 (`bitsandbytes`) | 10,204.2 ms/query | **4.3 tok/s** | 5.741 GB | On-demand summarization & safety QA |

### Grounded VLM Verification Output (Actual Tesla T4 Trace)
- **Query:** *"When did a worker without a helmet enter the restricted forklift lane and what is the risk?"*
- **Grounded Evidence Passed:** Keyframe `vid01_f002` (`t = 4.0s`, detected `['forklift', 'person_no_helmet']`, zone intrusion alert) + `720×1280` image tensor.
- **Actual `Qwen2.5-VL-3B` Response:**
  > *"Answer: The worker without a helmet entered the restricted forklift lane at 4.0 seconds. The risk is that the worker may be injured by the moving forklift if they do not wear a helmet."*

### Architectural & Performance Bottleneck Insights
1. **The `2,130×` Perception-to-VLM Gap:** Running a VLM directly across continuous 30 FPS camera feeds is economically and thermally infeasible. Filtering frames via **TensorRT Detection + ByteTrack-style MOT + Zone Intrusion Rules** (`4.8 ms`) and **SigLIP Semantic Indexing** (`14.5 ms/frame`) cuts VLM invocations by `>99%`, invoking `Qwen2.5-VL-3B` solely on alert intervals or operator queries.
2. **Depth Estimation Bottleneck (`156.0 ms`, `6.4 FPS`):** Eager `Depth-Anything-V2-Small` ran at `6.4 FPS` on T4 due to emulated `bfloat16` overhead on Turing (SM 7.5 lacks native BF16 Tensor Cores) and uncompiled ViT attention. Exporting Depth Anything V2 to **TensorRT FP16** and triggering it only on zone-intrusion frames brings depth overhead well within real-time budgets.
3. **VLM Decode Bottleneck (`4.3 tok/s`):** `bitsandbytes` 4-bit dequantization inside standard Hugging Face `generate()` is severely memory-bandwidth limited on T4. Migrating Stage 3 to **vLLM / TensorRT-LLM (AWQ / FP16)** is projected to improve VLM decode speed by `5–8×` (`25–35+ tok/s`).

---

## 4. CV Data Hygiene, Tracking & End-to-End Verification

To prevent common Computer Vision dataset failure modes prior to training or benchmarking, VisionForge-VSS enforces a deterministic CV audit (`visionforge audit`) and unit-tested perception/QA harness (`12 pytest tests, 88% coverage`):

| Verification Component | Real Behavior Verified |
|---|---|
| **CV Data Quality & Anti-Leakage (`hygiene.py`)** | Audited synthetic multi-camera warehouse suite (`13 raw → 10 clean`): flagged and removed `1` proprietary-license clip, `1` inverted bounding box `(500,200,300,400)`, and `1` near-duplicate frame (`64-bit dHash Hamming = 1`), while enforcing **zero video/scene leakage** across train/val/test splits (`detect_video_leakage == ∅`). |
| **Two-Stage ByteTrack-Style MOT (`tracker.py`)** | Verified high-confidence track association (`conf >= 0.50`) + low-confidence occlusion recovery (`0.15 <= conf < 0.50`) maintaining consistent `track_id`, plus automatic merging into `zone_intrusion` and `ppe_violation` timestamp intervals. |
| **End-to-End Smoke Verification (`eval-vss`)** | On the 3-video / 3-query synthetic fixture suite, deterministic verification confirmed `100%` `Recall@1`, `1.000` `MRR`, and `1.000` `tIoU@0.5` *(fixture unit verification; not a real-world benchmark accuracy claim)*. |

---

## 5. Multi-GPU Scaling Design & Future Work

VisionForge-VSS includes automated VRAM-tiered configs (`recommended_gpu_workload(vram_gb)`):
- **T4-16GB (Completed in this report):** `YOLO11s` TensorRT FP16, `ViT-B-16-SigLIP`, `Depth-Anything-V2-Small`, `Qwen2.5-VL-3B` (4-bit).
- **L4-24GB / A100-80GB (Ready in `configs/benchmark_a100_80gb.yaml`):** Multi-backbone CNN vs. Transformer TensorRT comparison (`YOLO11s` vs. `YOLO11x` vs. `RT-DETR-L` across `BS=1, 8, 32`), `SigLIP-SO400M-384`, `Depth-Anything-V2-Large (335M)`, and `Qwen2.5-VL-3B` vs. `7B` pure BF16 scaling ablation.
- **Next Production Steps:**
  1. Calibrate **TensorRT INT8** on real warehouse/COCO calibration frames and measure exact `ΔmAP@0.5` alongside FPS speedup.
  2. Export `Depth-Anything-V2` to TensorRT FP16 and serve `Qwen2.5-VL-3B` via `vLLM` to eliminate the `156 ms` depth and `4.3 tok/s` VLM bottlenecks.
  3. Benchmark end-to-end retrieval & temporal QA accuracy on public video benchmarks (`ActivityNet-QA` / `NExT-QA` subset).
