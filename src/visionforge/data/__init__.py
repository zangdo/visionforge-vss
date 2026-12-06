"""CV data schemas, synthetic smart-space fixtures, and anti-leakage hygiene audit."""

from visionforge.data.hygiene import (
    CVHygieneConfig,
    compute_dhash_from_grid,
    detect_video_leakage,
    hamming_distance_hex,
    run_cv_hygiene_pipeline,
)
from visionforge.data.schema import (
    BoundingBox,
    CVAuditReport,
    FrameRecord,
    TrackEvent,
    VideoQASample,
    ZonePolygon,
)
from visionforge.data.synthetic import WAREHOUSE_ZONES, build_demo_video_dataset

__all__ = [
    "WAREHOUSE_ZONES",
    "BoundingBox",
    "CVAuditReport",
    "CVHygieneConfig",
    "FrameRecord",
    "TrackEvent",
    "VideoQASample",
    "ZonePolygon",
    "build_demo_video_dataset",
    "compute_dhash_from_grid",
    "detect_video_leakage",
    "hamming_distance_hex",
    "run_cv_hygiene_pipeline",
]
