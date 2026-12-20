"""Multi-subject association by greedy IoU, with a short occlusion coast.

The numeric gate matches ``ZoneTrackerEngine`` in
``src/models/zone_tracker_engine.py``: a detection joins an existing track when
intersection-over-union is at least 0.32, and a track is kept for 2.5 seconds
after its last match. Matching is greedy in detection order. It is not a
Hungarian assignment.

``ZoneTrackerEngine`` calls ``iou_xyxy`` for person boxes. This module adds the
same association to COCO-17 detections so joint tracks keep an identity while
the box is briefly missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Same gates as ZoneTrackerEngine._TRACK_IOU and _TRACK_TIMEOUT_SEC.
ASSOCIATION_IOU = 0.32
COAST_TIMEOUT_SEC = 2.5


def iou_xyxy(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Intersection over union for two ``xyxy`` boxes.

    Zero-area boxes use a minimum side of 1 so the denominator stays positive.
    That is the same guard as ``ZoneTrackerEngine._iou``.
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, ax2 - ax1) * max(1.0, ay2 - ay1)
    area_b = max(1.0, bx2 - bx1) * max(1.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


@dataclass
class Detection:
    """One detector box, optionally with COCO-17 joints in original pixels."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 0.0
    keypoints: np.ndarray | None = None

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class Track:
    """A subject identity across frames.

    ``coasting`` is true on frames where no detection matched and the last box
    is being held until ``COAST_TIMEOUT_SEC``.
    """

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    keypoints: np.ndarray | None
    first_seen: float
    last_seen: float
    coasting: bool = False
    hits: int = 1

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class IoUTracker:
    """Greedy IoU tracker with occlusion coasting.

    ``now`` is a monotonic timestamp in seconds. Video demos should pass the
    frame clock (``frame_index / fps``), not the wall time spent inside the model.
    """

    iou_threshold: float = ASSOCIATION_IOU
    coast_timeout_sec: float = COAST_TIMEOUT_SEC
    _tracks: dict[int, Track] = field(default_factory=dict)
    _next_id: int = 1

    def update(self, detections: list[Detection], now: float) -> list[Track]:
        """Associate ``detections`` and return live tracks, including coasting ones."""
        unmatched = set(self._tracks)
        for detection in detections:
            best_id: int | None = None
            best_iou = 0.0
            for track_id in list(unmatched):
                track = self._tracks[track_id]
                score = iou_xyxy(track.xyxy, detection.xyxy)
                if score >= self.iou_threshold and score > best_iou:
                    best_iou = score
                    best_id = track_id
            if best_id is None:
                track_id = self._next_id
                self._next_id += 1
                self._tracks[track_id] = Track(
                    track_id=track_id,
                    x1=detection.x1,
                    y1=detection.y1,
                    x2=detection.x2,
                    y2=detection.y2,
                    confidence=detection.confidence,
                    keypoints=None if detection.keypoints is None else np.array(detection.keypoints, copy=True),
                    first_seen=now,
                    last_seen=now,
                    coasting=False,
                    hits=1,
                )
                continue
            unmatched.discard(best_id)
            track = self._tracks[best_id]
            track.x1 = detection.x1
            track.y1 = detection.y1
            track.x2 = detection.x2
            track.y2 = detection.y2
            track.confidence = detection.confidence
            if detection.keypoints is not None:
                track.keypoints = np.array(detection.keypoints, copy=True)
            track.last_seen = now
            track.coasting = False
            track.hits += 1

        for track_id in list(unmatched):
            track = self._tracks[track_id]
            if now - track.last_seen > self.coast_timeout_sec:
                del self._tracks[track_id]
            else:
                track.coasting = True
        return list(self._tracks.values())
