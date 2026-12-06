"""Two-stage ByteTrack-inspired multi-object tracker and zone-intrusion event extractor."""

from __future__ import annotations

from dataclasses import dataclass

from visionforge.data.schema import BoundingBox, FrameRecord, TrackEvent, ZonePolygon
from visionforge.perception.detector import compute_iou


@dataclass
class _TrackState:
    track_id: int
    box: BoundingBox
    missed_frames: int = 0


class ByteStyleTracker:
    """Two-stage IoU multi-object tracker (high-confidence match + low-confidence recovery)."""

    def __init__(
        self,
        conf_high: float = 0.50,
        conf_low: float = 0.15,
        iou_threshold: float = 0.25,
        max_age: int = 15,
    ) -> None:
        self.conf_high = conf_high
        self.conf_low = conf_low
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def _associate(
        self,
        track_ids: list[int],
        detections: list[BoundingBox],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Greedy highest-IoU class-consistent matching."""
        pairs: list[tuple[float, int, int]] = []
        for tid in track_ids:
            t_box = self._tracks[tid].box
            for d_idx, det in enumerate(detections):
                if det.label != t_box.label:
                    continue
                iou = compute_iou(t_box, det)
                if iou >= self.iou_threshold:
                    pairs.append((iou, tid, d_idx))

        pairs.sort(key=lambda x: x[0], reverse=True)
        matched_tids: set[int] = set()
        matched_dets: set[int] = set()
        matches: list[tuple[int, int]] = []

        for _, tid, d_idx in pairs:
            if tid in matched_tids or d_idx in matched_dets:
                continue
            matched_tids.add(tid)
            matched_dets.add(d_idx)
            matches.append((tid, d_idx))

        unmatched_tids = [tid for tid in track_ids if tid not in matched_tids]
        unmatched_dets = [idx for idx in range(len(detections)) if idx not in matched_dets]
        return matches, unmatched_tids, unmatched_dets

    def update(self, detections: list[BoundingBox]) -> list[BoundingBox]:
        """Update active tracks with current frame detections and return tracked boxes."""
        high_dets = [d for d in detections if d.confidence >= self.conf_high]
        low_dets = [d for d in detections if self.conf_low <= d.confidence < self.conf_high]

        active_ids = list(self._tracks.keys())
        tracked_output: list[BoundingBox] = []

        # Stage 1: match active tracks with high-confidence detections
        m1, rem_tids, rem_high = self._associate(active_ids, high_dets)
        for tid, d_idx in m1:
            box = high_dets[d_idx].model_copy(update={"track_id": tid})
            self._tracks[tid] = _TrackState(track_id=tid, box=box, missed_frames=0)
            tracked_output.append(box)

        # Stage 2: recover unmatched tracks using low-confidence detections (occlusion recovery)
        m2, still_unmatched_tids, _ = self._associate(rem_tids, low_dets)
        for tid, d_idx in m2:
            box = low_dets[d_idx].model_copy(update={"track_id": tid})
            self._tracks[tid] = _TrackState(track_id=tid, box=box, missed_frames=0)
            tracked_output.append(box)

        # Age out lost tracks
        for tid in still_unmatched_tids:
            self._tracks[tid].missed_frames += 1
            if self._tracks[tid].missed_frames > self.max_age:
                del self._tracks[tid]

        # Spawn new tracks for unmatched high-confidence detections
        for d_idx in rem_high:
            tid = self._next_id
            self._next_id += 1
            box = high_dets[d_idx].model_copy(update={"track_id": tid})
            self._tracks[tid] = _TrackState(track_id=tid, box=box, missed_frames=0)
            tracked_output.append(box)

        return tracked_output


def extract_spatiotemporal_events(
    video_id: str,
    tracked_frames: list[tuple[FrameRecord, list[BoundingBox]]],
    zones: list[ZonePolygon],
) -> list[TrackEvent]:
    """Convert frame-level tracked boxes into merged zone-intrusion & PPE safety events."""
    active_intervals: dict[tuple[str, int, str], dict] = {}
    finished_events: list[TrackEvent] = []
    event_counter = 1

    ordered = sorted(tracked_frames, key=lambda item: item[0].timestamp_s)
    for frame, boxes in ordered:
        current_keys: set[tuple[str, int, str]] = set()
        for box in boxes:
            tid = box.track_id or 0
            cx, cy = box.center

            # Check zone intrusions
            for zone in zones:
                if box.label in zone.restricted_classes and zone.contains_point(cx, cy):
                    key = ("zone_intrusion", tid, zone.name)
                    current_keys.add(key)
                    if key not in active_intervals:
                        active_intervals[key] = {
                            "label": box.label,
                            "start_s": frame.timestamp_s,
                            "end_s": frame.timestamp_s,
                            "conf": box.confidence,
                        }
                    else:
                        active_intervals[key]["end_s"] = frame.timestamp_s
                        active_intervals[key]["conf"] = max(
                            active_intervals[key]["conf"], box.confidence
                        )

            # Check PPE violations regardless of zone
            if "no_helmet" in box.label:
                key = ("ppe_violation", tid, "Site-Wide PPE")
                current_keys.add(key)
                if key not in active_intervals:
                    active_intervals[key] = {
                        "label": box.label,
                        "start_s": frame.timestamp_s,
                        "end_s": frame.timestamp_s,
                        "conf": box.confidence,
                    }
                else:
                    active_intervals[key]["end_s"] = frame.timestamp_s

        # Close intervals that ended before this frame
        for key in list(active_intervals.keys()):
            if key not in current_keys:
                ev_type, tid, z_name = key
                info = active_intervals.pop(key)
                finished_events.append(
                    TrackEvent(
                        event_id=f"{video_id}_ev{event_counter:03d}",
                        video_id=video_id,
                        event_type=ev_type,  # type: ignore[arg-type]
                        label=info["label"],
                        track_id=tid,
                        zone_name=z_name,
                        start_s=info["start_s"],
                        end_s=info["end_s"],
                        confidence=round(info["conf"], 3),
                        description=(
                            f"{info['label']} (track #{tid}) triggered {ev_type} "
                            f"in {z_name} from {info['start_s']:.1f}s to {info['end_s']:.1f}s."
                        ),
                    )
                )
                event_counter += 1

    # Flush remaining open intervals at end of video
    for key, info in active_intervals.items():
        ev_type, tid, z_name = key
        finished_events.append(
            TrackEvent(
                event_id=f"{video_id}_ev{event_counter:03d}",
                video_id=video_id,
                event_type=ev_type,  # type: ignore[arg-type]
                label=info["label"],
                track_id=tid,
                zone_name=z_name,
                start_s=info["start_s"],
                end_s=info["end_s"],
                confidence=round(info["conf"], 3),
                description=(
                    f"{info['label']} (track #{tid}) triggered {ev_type} "
                    f"in {z_name} from {info['start_s']:.1f}s to {info['end_s']:.1f}s."
                ),
            )
        )
        event_counter += 1

    finished_events.sort(key=lambda e: (e.start_s, e.event_type))
    return finished_events
