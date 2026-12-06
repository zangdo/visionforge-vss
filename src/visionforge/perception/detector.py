"""Object detection backends (Ultralytics YOLO/RT-DETR/TensorRT & Mock) and mAP@0.5 evaluator."""

from __future__ import annotations

import random
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field

from visionforge.data.schema import BoundingBox, FrameRecord


class DetectionResult(BaseModel):
    """Per-frame detector output with inference timing."""

    frame_id: str
    boxes: list[BoundingBox] = Field(default_factory=list)
    latency_ms: float = 0.0


class MAPReport(BaseModel):
    """Detection accuracy summary across classes."""

    map50: float
    per_class_ap50: dict[str, float] = Field(default_factory=dict)
    total_predictions: int = 0
    total_ground_truth: int = 0
    mean_latency_ms: float = 0.0


def compute_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two axis-aligned boxes."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


def _average_precision_101(recalls: list[float], precisions: list[float]) -> float:
    """COCO-style 101-point interpolated Average Precision."""
    if not recalls or not precisions:
        return 0.0
    ap = 0.0
    for thr in [i / 100.0 for i in range(101)]:
        valid_p = [p for r, p in zip(recalls, precisions, strict=True) if r >= thr]
        ap += max(valid_p) if valid_p else 0.0
    return ap / 101.0


def compute_map50(
    predictions_by_frame: dict[str, list[BoundingBox]],
    gts_by_frame: dict[str, list[BoundingBox]],
    *,
    iou_threshold: float = 0.50,
    mean_latency_ms: float = 0.0,
) -> MAPReport:
    """Compute per-class AP@0.5 and macro mAP@0.5 deterministically."""
    classes = sorted(
        {
            b.label
            for boxes in list(gts_by_frame.values()) + list(predictions_by_frame.values())
            for b in boxes
        }
    )

    per_class_ap: dict[str, float] = {}
    total_preds = sum(len(v) for v in predictions_by_frame.values())
    total_gts = sum(len(v) for v in gts_by_frame.values())

    for cls in classes:
        cls_gts: dict[str, list[BoundingBox]] = {}
        cls_matched: dict[str, list[bool]] = {}
        num_gt = 0
        for fid, boxes in gts_by_frame.items():
            c_boxes = [b for b in boxes if b.label == cls]
            if c_boxes:
                cls_gts[fid] = c_boxes
                cls_matched[fid] = [False] * len(c_boxes)
                num_gt += len(c_boxes)
        if num_gt == 0:
            continue

        cls_preds: list[tuple[str, BoundingBox]] = []
        for fid, boxes in predictions_by_frame.items():
            for b in boxes:
                if b.label == cls:
                    cls_preds.append((fid, b))
        cls_preds.sort(key=lambda item: item[1].confidence, reverse=True)

        tp = 0
        fp = 0
        recalls: list[float] = []
        precisions: list[float] = []
        for fid, pred in cls_preds:
            g_list = cls_gts.get(fid, [])
            best_iou = 0.0
            best_idx = -1
            for idx, gt in enumerate(g_list):
                if cls_matched[fid][idx]:
                    continue
                iou = compute_iou(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_iou >= iou_threshold and best_idx >= 0:
                cls_matched[fid][best_idx] = True
                tp += 1
            else:
                fp += 1
            recalls.append(tp / num_gt)
            precisions.append(tp / (tp + fp))

        per_class_ap[cls] = round(_average_precision_101(recalls, precisions), 4)

    macro_map = round(sum(per_class_ap.values()) / len(per_class_ap), 4) if per_class_ap else 0.0
    return MAPReport(
        map50=macro_map,
        per_class_ap50=per_class_ap,
        total_predictions=total_preds,
        total_ground_truth=total_gts,
        mean_latency_ms=round(mean_latency_ms, 3),
    )


class DetectorBackend(ABC):
    """Abstract detector interface supporting PyTorch, ONNX, TensorRT, and Mock."""

    @abstractmethod
    def predict(self, frame: FrameRecord, image: Any = None) -> DetectionResult:
        """Run object detection on a single frame."""


class MockDetectorBackend(DetectorBackend):
    """Deterministic simulated detector modeling runtime speed vs. quantization jitter."""

    PROFILES: dict[str, dict[str, float]] = {
        "pytorch_fp32": {"jitter_px": 2.0, "drop_prob": 0.02, "latency_ms": 14.5},
        "pytorch_fp16": {"jitter_px": 2.2, "drop_prob": 0.02, "latency_ms": 8.4},
        "onnx_fp16": {"jitter_px": 2.3, "drop_prob": 0.02, "latency_ms": 6.2},
        "tensorrt_fp16": {"jitter_px": 2.4, "drop_prob": 0.02, "latency_ms": 3.4},
        "tensorrt_int8": {"jitter_px": 5.5, "drop_prob": 0.05, "latency_ms": 2.1},
    }

    def __init__(self, runtime_profile: str = "tensorrt_fp16", seed: int = 42) -> None:
        cfg = self.PROFILES.get(runtime_profile, self.PROFILES["tensorrt_fp16"])
        self.runtime_profile = runtime_profile
        self.jitter_px = cfg["jitter_px"]
        self.drop_prob = cfg["drop_prob"]
        self.base_latency_ms = cfg["latency_ms"]
        self._rng = random.Random(seed)

    def predict(self, frame: FrameRecord, image: Any = None) -> DetectionResult:
        preds: list[BoundingBox] = []
        for gt in frame.ground_truth_boxes:
            if self._rng.random() < self.drop_prob:
                continue
            j = self.jitter_px
            x1 = max(0.0, gt.x1 + self._rng.uniform(-j, j))
            y1 = max(0.0, gt.y1 + self._rng.uniform(-j, j))
            x2 = min(float(frame.width), max(x1 + 4.0, gt.x2 + self._rng.uniform(-j, j)))
            y2 = min(float(frame.height), max(y1 + 4.0, gt.y2 + self._rng.uniform(-j, j)))
            conf = round(self._rng.uniform(0.72, 0.98), 3)
            preds.append(BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, label=gt.label, confidence=conf))

        lat = round(self.base_latency_ms * self._rng.uniform(0.92, 1.08), 3)
        return DetectionResult(frame_id=frame.frame_id, boxes=preds, latency_ms=lat)


class UltralyticsDetectorBackend(DetectorBackend):
    """Real GPU detector supporting YOLO11/RT-DETR (.pt, .onnx, TensorRT .engine)."""

    def __init__(
        self, model_path: str = "yolo11s.pt", imgsz: int = 640, conf: float = 0.15
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics not installed. Run: pip install -e '.[vision]'"
            ) from exc

        self._model = YOLO(model_path)
        self._imgsz = imgsz
        self._conf = conf

    def predict(self, frame: FrameRecord, image: Any = None) -> DetectionResult:
        if image is None:
            raise ValueError("UltralyticsDetectorBackend requires an image path or ndarray")
        t0 = time.perf_counter()
        results = self._model.predict(image, imgsz=self._imgsz, conf=self._conf, verbose=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        boxes: list[BoundingBox] = []
        res = results[0]
        names = res.names
        for b in res.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            cls_id = int(b.cls[0].item())
            conf = float(b.conf[0].item())
            boxes.append(
                BoundingBox(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    label=str(names.get(cls_id, cls_id)),
                    confidence=round(conf, 4),
                )
            )
        return DetectionResult(
            frame_id=frame.frame_id, boxes=boxes, latency_ms=round(elapsed_ms, 3)
        )


def evaluate_detector(backend: DetectorBackend, frames: list[FrameRecord]) -> MAPReport:
    """Run a detector backend across frames and return mAP@0.5 + latency."""
    preds_map: dict[str, list[BoundingBox]] = defaultdict(list)
    gts_map: dict[str, list[BoundingBox]] = defaultdict(list)
    latencies: list[float] = []

    for f in frames:
        res = backend.predict(f)
        preds_map[f.frame_id] = res.boxes
        gts_map[f.frame_id] = f.ground_truth_boxes
        latencies.append(res.latency_ms)

    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    return compute_map50(preds_map, gts_map, mean_latency_ms=mean_lat)
