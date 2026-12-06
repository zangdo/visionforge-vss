"""Canonical Pydantic schemas for video frames, detections, tracks, events, and CV audits."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Axis-aligned 2D bounding box in pixel coordinates [x1, y1, x2, y2]."""

    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    confidence: float = 1.0
    track_id: int | None = None

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


class ZonePolygon(BaseModel):
    """Rectangular restricted/monitored zone in a smart-space camera view."""

    zone_id: str
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    restricted_classes: list[str] = Field(default_factory=list)

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class FrameRecord(BaseModel):
    """Single sampled video frame with annotations, caption, and perceptual hash."""

    frame_id: str
    video_id: str
    scene_id: str
    frame_idx: int
    timestamp_s: float
    width: int = 1280
    height: int = 720
    dhash_hex: str = ""
    caption: str = ""
    license: str = "apache-2.0"
    split: Literal["train", "val", "test"] | None = None
    ground_truth_boxes: list[BoundingBox] = Field(default_factory=list)


class TrackEvent(BaseModel):
    """Structured spatiotemporal event extracted by tracker + zone engine."""

    event_id: str
    video_id: str
    event_type: Literal["zone_intrusion", "ppe_violation", "object_presence", "congestion"]
    label: str
    track_id: int
    zone_name: str | None = None
    start_s: float
    end_s: float
    confidence: float = 1.0
    description: str


class VideoQASample(BaseModel):
    """Benchmark sample for Video Search & Temporal QA evaluation."""

    query_id: str
    video_id: str
    question: str
    expected_answer_keywords: list[str]
    expected_start_s: float
    expected_end_s: float
    relevant_frame_ids: list[str] = Field(default_factory=list)


class CVRejectionRecord(BaseModel):
    """Audit trail record for a frame dropped during CV data hygiene."""

    frame_id: str
    reason: str
    detail: str


class CVAuditReport(BaseModel):
    """Structured report for CV data quality, perceptual dedup, and anti-leakage checks."""

    total_raw_frames: int
    total_kept_frames: int
    dropped_license: int = 0
    dropped_invalid_bbox: int = 0
    dropped_duplicate_frame: int = 0
    leakage_videos_detected: int = 0
    split_frame_counts: dict[str, int] = Field(default_factory=dict)
    split_video_counts: dict[str, int] = Field(default_factory=dict)
    rejections_sample: list[CVRejectionRecord] = Field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            "# VisionForge-VSS — CV Data Quality & Anti-Leakage Audit Report",
            "",
            "| Metric | Count |",
            "|---|---:|",
            f"| Total raw frames | {self.total_raw_frames} |",
            f"| Dropped: license policy | {self.dropped_license} |",
            f"| Dropped: invalid bounding box / label | {self.dropped_invalid_bbox} |",
            f"| Dropped: dHash near-duplicate frame | {self.dropped_duplicate_frame} |",
            f"| Scene/Video leakage detected & fixed | {self.leakage_videos_detected} |",
            f"| **Total kept frames** | **{self.total_kept_frames}** |",
            "",
            "## Video-Level Split Distribution (Zero Scene Leakage)",
            "",
            "| Split | Videos | Frames |",
            "|---|---:|---:|",
        ]
        for sp in ("train", "val", "test"):
            lines.append(
                f"| `{sp}` | {self.split_video_counts.get(sp, 0)} | "
                f"{self.split_frame_counts.get(sp, 0)} |"
            )
        return "\n".join(lines) + "\n"
