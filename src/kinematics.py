"""Torso-normalized pose coordinates and per-joint velocity.

Image-normalized hip and shoulder positions use the same 0–1 frame frame as
the production pose adapter (``keypoints.xyn``) and the care-home fall update.
Vertical velocity there is

``(y_t - y_t-1) / dt``

with ``dt`` in seconds on that normalized axis.

The torso frame is a second representation for movement analysis. Its origin
is the midpoint of COCO hips 11 and 12. Its unit length is the distance from
that point to the midpoint of shoulders 5 and 6. A missing torso length leaves
the torso coordinates empty rather than inventing a scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.pose_estimator import LEFT_HIP, LEFT_SHOULDER, LEFT_WRIST, RIGHT_HIP, RIGHT_SHOULDER, RIGHT_WRIST

MIN_CONF = 0.20
MIN_TORSO = 1e-6


def _visible(joint: np.ndarray, min_conf: float = MIN_CONF) -> bool:
    if joint.shape[0] < 2:
        return False
    if not np.isfinite(joint[0]) or not np.isfinite(joint[1]):
        return False
    if joint.shape[0] >= 3 and float(joint[2]) < min_conf:
        return False
    return True


def _midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    if not _visible(a) or not _visible(b):
        return None
    return (a[:2] + b[:2]) / 2.0


def image_normalize(keypoints: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale pixel joints to the frame. Returns ``(17, 3)`` with x and y in 0–1."""
    joints = np.asarray(keypoints, dtype=np.float64).copy()
    if joints.shape != (17, 3):
        raise ValueError(f"expected (17, 3) keypoints, got {joints.shape}")
    if width <= 0 or height <= 0:
        raise ValueError("frame size must be positive")
    joints[:, 0] /= float(width)
    joints[:, 1] /= float(height)
    return joints


def torso_normalize(keypoints_px: np.ndarray) -> tuple[np.ndarray | None, float | None]:
    """Express joints relative to the hip midpoint, in torso-length units.

    Returns ``(coords, torso_length)``. ``coords`` is ``(17, 2)`` and is ``nan``
    where a joint is below ``MIN_CONF``. Both values are ``None`` when the
    shoulder–hip distance is too small to use as a scale.
    """
    joints = np.asarray(keypoints_px, dtype=np.float64)
    if joints.shape[0] < 13 or joints.shape[1] < 2:
        return None, None
    hip = _midpoint(joints[LEFT_HIP], joints[RIGHT_HIP])
    shoulder = _midpoint(joints[LEFT_SHOULDER], joints[RIGHT_SHOULDER])
    if hip is None or shoulder is None:
        return None, None
    length = float(np.hypot(*(shoulder - hip)))
    if length < MIN_TORSO:
        return None, None
    coords = np.full((17, 2), np.nan, dtype=np.float64)
    for index in range(min(17, len(joints))):
        if _visible(joints[index]):
            coords[index] = (joints[index, :2] - hip) / length
    return coords, length


def hip_shoulder_normalized(keypoints_norm: np.ndarray) -> tuple[float, float, float] | None:
    """Return image-normalized ``(hip_x, hip_y, shoulder_y)`` for the fall state.

    Hip and shoulder are midpoints of COCO 11/12 and 5/6. This is the coordinate
    pair read by the care-home descent check.
    """
    joints = np.asarray(keypoints_norm, dtype=np.float64)
    hip = _midpoint(joints[LEFT_HIP], joints[RIGHT_HIP])
    shoulder = _midpoint(joints[LEFT_SHOULDER], joints[RIGHT_SHOULDER])
    if hip is None or shoulder is None:
        return None
    return float(hip[0]), float(hip[1]), float(shoulder[1])


def primary_wrist(keypoints_norm: np.ndarray) -> tuple[float, float] | None:
    """Image-normalized wrist with the higher confidence, if either is visible.

    The production pose adapter stores ``hand_x`` as the box's right edge and
    ``hand_y`` as the shoulder row. This function returns the anatomical wrist
    (COCO 9 or 10) for kinematic analysis.
    """
    joints = np.asarray(keypoints_norm, dtype=np.float64)
    candidates = []
    for index in (LEFT_WRIST, RIGHT_WRIST):
        if index < len(joints) and _visible(joints[index]):
            score = float(joints[index, 2]) if joints.shape[1] >= 3 else 1.0
            candidates.append((score, float(joints[index, 0]), float(joints[index, 1])))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    _, x, y = candidates[0]
    return x, y


@dataclass
class KinematicSample:
    """One track at one timestamp."""

    track_id: int
    coasting: bool
    hip_x: float | None = None
    hip_y: float | None = None
    shoulder_y: float | None = None
    hip_velocity: float | None = None
    shoulder_velocity: float | None = None
    wrist_xy: tuple[float, float] | None = None
    torso_keypoints: np.ndarray | None = None
    torso_length_px: float | None = None
    torso_speed: float | None = None


@dataclass
class _Memory:
    t: float
    hip_y: float
    shoulder_y: float
    torso: np.ndarray | None


@dataclass
class KinematicTracker:
    """Per-track joint velocity. A coast frame does not invent a displacement.

    The next real observation after a coast becomes the new baseline, so a
    gap is not divided into a false velocity.
    """

    _memory: dict[int, _Memory] = field(default_factory=dict)

    def update(
        self,
        track_id: int,
        keypoints_px: np.ndarray | None,
        *,
        width: int,
        height: int,
        timestamp: float,
        coasting: bool,
    ) -> KinematicSample:
        sample = KinematicSample(track_id=track_id, coasting=coasting)
        if coasting or keypoints_px is None:
            # Drop the baseline so the next real frame is not divided across the gap.
            self._memory.pop(track_id, None)
            return sample
        normalized = image_normalize(keypoints_px, width, height)
        center = hip_shoulder_normalized(normalized)
        torso, length = torso_normalize(keypoints_px)
        sample.torso_keypoints = torso
        sample.torso_length_px = length
        sample.wrist_xy = primary_wrist(normalized)
        if center is None:
            return sample
        sample.hip_x, sample.hip_y, sample.shoulder_y = center
        previous = self._memory.get(track_id)
        if previous is not None:
            dt = float(timestamp) - previous.t
            if dt > 0.0:
                sample.hip_velocity = (sample.hip_y - previous.hip_y) / dt
                sample.shoulder_velocity = (sample.shoulder_y - previous.shoulder_y) / dt
                sample.torso_speed = _torso_speed(previous.torso, torso, dt)
        self._memory[track_id] = _Memory(
            t=float(timestamp),
            hip_y=float(sample.hip_y),
            shoulder_y=float(sample.shoulder_y),
            torso=None if torso is None else np.array(torso, copy=True),
        )
        return sample

    def drop(self, track_id: int) -> None:
        self._memory.pop(track_id, None)


def _torso_speed(previous: np.ndarray | None, current: np.ndarray | None, dt: float) -> float | None:
    if previous is None or current is None or dt <= 0.0:
        return None
    delta = current - previous
    finite = np.isfinite(delta).all(axis=1)
    if not np.any(finite):
        return None
    speeds = np.hypot(delta[finite, 0], delta[finite, 1]) / dt
    return float(np.mean(speeds))
