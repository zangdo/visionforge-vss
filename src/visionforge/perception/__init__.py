"""Perception layer: object detection, mAP@0.5, ByteTrack-style MOT, and video retrieval."""

from visionforge.perception.detector import (
    DetectionResult,
    DetectorBackend,
    MAPReport,
    MockDetectorBackend,
    UltralyticsDetectorBackend,
    compute_iou,
    compute_map50,
    evaluate_detector,
)
from visionforge.perception.retriever import (
    DeterministicTextEmbedder,
    EmbedderBackend,
    RetrievalMetrics,
    SearchHit,
    SigLIPEmbedderBackend,
    VideoSearchIndex,
    evaluate_retrieval,
)
from visionforge.perception.tracker import ByteStyleTracker, extract_spatiotemporal_events

__all__ = [
    "ByteStyleTracker",
    "DetectionResult",
    "DetectorBackend",
    "DeterministicTextEmbedder",
    "EmbedderBackend",
    "MAPReport",
    "MockDetectorBackend",
    "RetrievalMetrics",
    "SearchHit",
    "SigLIPEmbedderBackend",
    "UltralyticsDetectorBackend",
    "VideoSearchIndex",
    "compute_iou",
    "compute_map50",
    "evaluate_detector",
    "evaluate_retrieval",
    "extract_spatiotemporal_events",
]
