"""CV Data Hygiene: dHash near-duplicate frame dedup, bbox/license audit, & anti-leakage split."""

from __future__ import annotations

import random
from collections import defaultdict

from pydantic import BaseModel, Field

from visionforge.data.schema import CVAuditReport, CVRejectionRecord, FrameRecord

DEFAULT_ALLOWED_LICENSES: set[str] = {
    "mit",
    "apache-2.0",
    "bsd-3-clause",
    "cc-by-4.0",
    "cc0-1.0",
}


class CVHygieneConfig(BaseModel):
    """Configuration for computer vision dataset quality auditing."""

    seed: int = 42
    max_hamming_distance: int = 4
    min_box_area_px: float = 16.0
    enforce_video_level_split: bool = True
    require_known_license: bool = True
    allowed_licenses: set[str] = Field(default_factory=lambda: set(DEFAULT_ALLOWED_LICENSES))
    train_ratio: float = 0.60
    val_ratio: float = 0.20


def compute_dhash_from_grid(gray_grid: list[list[float]]) -> str:
    """Compute a 64-bit difference hash (dHash) hex string from an 8x9 grayscale pixel grid."""
    bits = 0
    for row in gray_grid[:8]:
        for col in range(8):
            bits = (bits << 1) | (1 if row[col] < row[col + 1] else 0)
    return f"{bits:016x}"


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """Compute Hamming distance between two 64-bit hex perceptual hashes."""
    if not hex_a or not hex_b:
        return 64
    xor_val = int(hex_a, 16) ^ int(hex_b, 16)
    return xor_val.bit_count()


def validate_frame_boxes(frame: FrameRecord, min_area: float = 16.0) -> tuple[bool, str]:
    """Validate bounding box coordinates, bounds, and minimum area."""
    for box in frame.ground_truth_boxes:
        if not box.label.strip():
            return False, "Empty class label"
        if box.x2 <= box.x1 or box.y2 <= box.y1:
            return False, f"Inverted bbox coordinates: ({box.x1},{box.y1},{box.x2},{box.y2})"
        if box.x1 < 0 or box.y1 < 0 or box.x2 > frame.width or box.y2 > frame.height:
            return (
                False,
                f"Out-of-bounds bbox for {frame.width}x{frame.height}: "
                f"({box.x1},{box.y1},{box.x2},{box.y2})",
            )
        if box.area < min_area:
            return False, f"Degenerate bbox area={box.area:.1f} < {min_area}"
    return True, ""


def detect_video_leakage(frames: list[FrameRecord]) -> set[str]:
    """Return video_ids whose frames appear in more than one split (train/val/test)."""
    splits_by_video: dict[str, set[str]] = defaultdict(set)
    for f in frames:
        if f.split is not None:
            splits_by_video[f.video_id].add(f.split)
    return {vid for vid, sps in splits_by_video.items() if len(sps) > 1}


def video_level_split(
    frames: list[FrameRecord],
    *,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, list[FrameRecord]]:
    """Group frames by video_id so no scene/video ever leaks across train/val/test."""
    by_video: dict[str, list[FrameRecord]] = defaultdict(list)
    for f in frames:
        by_video[f.video_id].append(f)

    video_ids = sorted(by_video.keys())
    rng = random.Random(seed)
    rng.shuffle(video_ids)

    n = len(video_ids)
    n_train = max(1, int(round(n * train_ratio))) if n >= 3 else max(1, n - 1) if n > 1 else n
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = n - 2
        n_val = 1

    split_map: dict[str, str] = {}
    for idx, vid in enumerate(video_ids):
        if idx < n_train:
            split_map[vid] = "train"
        elif idx < n_train + n_val:
            split_map[vid] = "val"
        else:
            split_map[vid] = "test"

    splits: dict[str, list[FrameRecord]] = {"train": [], "val": [], "test": []}
    for vid, vid_frames in by_video.items():
        sp = split_map[vid]
        for f in sorted(vid_frames, key=lambda x: x.timestamp_s):
            splits[sp].append(f.model_copy(update={"split": sp}))
    return splits


def run_cv_hygiene_pipeline(
    frames: list[FrameRecord],
    config: CVHygieneConfig | None = None,
) -> tuple[dict[str, list[FrameRecord]], CVAuditReport]:
    """Run license check, bbox validation, dHash dedup, and anti-leakage video splitting."""
    cfg = config or CVHygieneConfig()
    rejections: list[CVRejectionRecord] = []
    dropped_license = 0
    dropped_bbox = 0
    dropped_dup = 0

    leaked_videos = detect_video_leakage(frames)

    # 1. License + BBox validation
    valid_frames: list[FrameRecord] = []
    for f in frames:
        if cfg.require_known_license and f.license.strip().lower() not in cfg.allowed_licenses:
            dropped_license += 1
            rejections.append(
                CVRejectionRecord(
                    frame_id=f.frame_id,
                    reason="license",
                    detail=f"Disallowed license '{f.license}'",
                )
            )
            continue

        ok_box, box_detail = validate_frame_boxes(f, min_area=cfg.min_box_area_px)
        if not ok_box:
            dropped_bbox += 1
            rejections.append(
                CVRejectionRecord(frame_id=f.frame_id, reason="invalid_bbox", detail=box_detail)
            )
            continue

        valid_frames.append(f)

    # 2. Perceptual dHash near-duplicate frame deduplication
    deduped: list[FrameRecord] = []
    kept_hashes: list[tuple[str, str]] = []
    for f in valid_frames:
        dup_hit: tuple[str, int] | None = None
        if f.dhash_hex:
            for prev_id, prev_hash in kept_hashes:
                dist = hamming_distance_hex(f.dhash_hex, prev_hash)
                if dist <= cfg.max_hamming_distance:
                    dup_hit = (prev_id, dist)
                    break
        if dup_hit is not None:
            dropped_dup += 1
            rejections.append(
                CVRejectionRecord(
                    frame_id=f.frame_id,
                    reason="duplicate_frame",
                    detail=f"dHash Hamming={dup_hit[1]} vs {dup_hit[0]}",
                )
            )
            continue
        if f.dhash_hex:
            kept_hashes.append((f.frame_id, f.dhash_hex))
        deduped.append(f)

    # 3. Video-level split (enforces zero video/scene leakage)
    if cfg.enforce_video_level_split or leaked_videos or any(f.split is None for f in deduped):
        splits = video_level_split(
            deduped,
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            seed=cfg.seed,
        )
    else:
        splits = {
            "train": [f for f in deduped if f.split == "train"],
            "val": [f for f in deduped if f.split == "val"],
            "test": [f for f in deduped if f.split == "test"],
        }

    report = CVAuditReport(
        total_raw_frames=len(frames),
        total_kept_frames=len(deduped),
        dropped_license=dropped_license,
        dropped_invalid_bbox=dropped_bbox,
        dropped_duplicate_frame=dropped_dup,
        leakage_videos_detected=len(leaked_videos),
        split_frame_counts={k: len(v) for k, v in splits.items()},
        split_video_counts={k: len({f.video_id for f in v}) for k, v in splits.items()},
        rejections_sample=rejections[:50],
    )
    return splits, report
