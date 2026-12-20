"""Behavioral state from a kinematic sequence.

The rule head repeats the care-home fall update and the close-contact speed
gate. Thresholds are the constants used by that rule.
Importing this file does not open the care database or raise an alert.

Labels
------
``upright``, ``descending``, ``fall``, ``prolonged_floor`` come from the fall
state machine. ``rapid_close_contact`` is the speed-and-proximity gate applied
to the closest pair of tracks. The production path runs that gate on a staff
track and a resident track, and it stores the hand as the box edge rather than
the wrist. The reference path has no role tags, so it uses the anatomical
wrist from ``kinematics.primary_wrist`` and reports the gate under its own name.

No sequence-classifier checkpoint is shipped. ``NeuralSequenceHead`` loads a
``torch.nn.Module`` only when a path is supplied and the module defines
``class_names``. A detection ``.pt`` file is left on the rule label.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.kinematics import KinematicSample

logger = logging.getLogger("modsense.classifier")

# Same numeric gates as the public fall rule.
FLOOR_HIP_Y = 0.72
FLOOR_SHOULDER_Y = 0.60
DOWN_HIP_VY = 0.90
DOWN_SHOULDER_VY = 0.45
STILL_VY = 0.08
DESCENT_MEMORY_SEC = 2.0
PROLONGED_FLOOR_SEC = 60.0
ABUSE_PROXIMITY = 0.22
ABUSE_HAND_SPEED = 1.5
ABUSE_COOLDOWN_SEC = 20.0

HISTORY = 32


@dataclass
class BehaviorReading:
    """Rule label for one track, plus the neural label when a head is loaded."""

    track_id: int
    label: str
    neural_label: str | None = None
    contact: bool = False


@dataclass
class _FallMemory:
    t: float | None = None
    hip_y: float | None = None
    shoulder_y: float | None = None
    descent_at: float | None = None
    fall: bool = False
    prolonged: bool = False
    still_since: float | None = None
    label: str = "unknown"

    def recover(self) -> None:
        self.fall = False
        self.prolonged = False
        self.still_since = None
        self.descent_at = None

    def update(self, hip_y: float, shoulder_y: float, moment: float) -> str:
        """One step of ``_update_fall_locked`` without writing an alert."""
        on_floor = hip_y >= FLOOR_HIP_Y and shoulder_y >= FLOOR_SHOULDER_Y
        if self.t is not None and self.hip_y is not None and self.shoulder_y is not None:
            dt = max(1e-3, moment - self.t)
            hip_vy = (hip_y - self.hip_y) / dt
            shoulder_vy = (shoulder_y - self.shoulder_y) / dt
            if hip_vy >= DOWN_HIP_VY and shoulder_vy >= DOWN_SHOULDER_VY:
                self.descent_at = moment
            still = abs(hip_vy) <= STILL_VY and abs(shoulder_vy) <= STILL_VY
            recent = self.descent_at is not None and (moment - float(self.descent_at)) <= DESCENT_MEMORY_SEC
            if on_floor and still and recent and not self.fall:
                self.fall = True
                self.still_since = moment
            elif self.fall and on_floor and still:
                if self.still_since is None:
                    self.still_since = moment
                elif (moment - float(self.still_since)) >= PROLONGED_FLOOR_SEC and not self.prolonged:
                    self.prolonged = True
            elif not on_floor:
                self.recover()
        self.t = moment
        self.hip_y = hip_y
        self.shoulder_y = shoulder_y
        if self.prolonged:
            self.label = "prolonged_floor"
        elif self.fall:
            self.label = "fall"
        elif (
            self.descent_at is not None
            and self.t is not None
            and (self.t - float(self.descent_at)) <= DESCENT_MEMORY_SEC
        ):
            self.label = "descending"
        else:
            self.label = "upright"
        return self.label


@dataclass
class _ContactMemory:
    t: float | None = None
    hand: tuple[float, float] | None = None
    until: float = 0.0

    def update(
        self,
        own_hip: tuple[float, float],
        other_hip: tuple[float, float],
        hand: tuple[float, float],
        moment: float,
    ) -> bool:
        """True on the frame the proximity and hand-speed gate opens."""
        gap = float(np.hypot(own_hip[0] - other_hip[0], own_hip[1] - other_hip[1]))
        fired = False
        if self.t is not None and self.hand is not None:
            dt = max(1e-3, moment - self.t)
            hand_step = float(np.hypot(hand[0] - self.hand[0], hand[1] - self.hand[1]))
            hand_speed = hand_step / dt
            hand_gap = float(np.hypot(hand[0] - other_hip[0], hand[1] - other_hip[1]))
            violent = gap <= ABUSE_PROXIMITY and hand_speed >= ABUSE_HAND_SPEED and hand_gap <= ABUSE_PROXIMITY
            if violent and moment >= self.until:
                self.until = moment + ABUSE_COOLDOWN_SEC
                fired = True
        self.t = moment
        self.hand = hand
        return fired


class NeuralSequenceHead:
    """Optional torch sequence module.

    The checkpoint must be a ``torch.nn.Module`` with ``class_names``.
    ``forward`` receives a float tensor of shape ``(1, T, 17, 2)`` containing
    torso-normalized joints. Any other file, including an Ultralytics detector
    checkpoint, leaves ``available`` false.
    """

    def __init__(self, weights: Path | str | None = None) -> None:
        self.available = False
        self.reason = "no sequence checkpoint configured"
        self.class_names: tuple[str, ...] = ()
        self._model: object | None = None
        if weights is None:
            return
        path = Path(weights)
        if not path.is_file():
            self.reason = f"sequence checkpoint not found: {path}"
            return
        try:
            import torch
        except Exception:
            self.reason = "torch is not installed"
            return
        try:
            module = torch.load(str(path), map_location="cpu")
        except Exception:
            logger.warning("Sequence checkpoint could not be read", exc_info=True)
            self.reason = "sequence checkpoint could not be read"
            return
        names = getattr(module, "class_names", None)
        if not hasattr(module, "forward") or not hasattr(module, "eval") or not names:
            self.reason = "checkpoint is not a sequence module with class_names; rule labels kept"
            return
        module.eval()
        self._model = module
        self.class_names = tuple(str(name) for name in names)
        self.available = True
        self.reason = "loaded"

    def predict(self, sequence: np.ndarray) -> str | None:
        """Return one class name, or ``None`` when the head cannot score the sequence."""
        if not self.available or self._model is None:
            return None
        array = np.asarray(sequence, dtype=np.float32)
        if array.ndim != 3 or array.shape[1:] != (17, 2):
            return None
        finite = np.isfinite(array)
        if not finite.any():
            return None
        filled = np.where(finite, array, 0.0)
        try:
            import torch
        except Exception:
            return None
        tensor = torch.from_numpy(filled).unsqueeze(0)
        try:
            with torch.no_grad():
                output = self._model(tensor)  # type: ignore[operator]
        except Exception:
            logger.debug("Sequence head forward failed", exc_info=True)
            return None
        if hasattr(output, "detach"):
            output = output.detach().float().cpu().numpy()
        scores = np.asarray(output).reshape(-1)
        if scores.size != len(self.class_names) or scores.size == 0:
            return None
        return self.class_names[int(np.argmax(scores))]


@dataclass
class BehaviorClassifier:
    """Per-track fall memory, pairwise contact gate, and optional neural head."""

    neural: NeuralSequenceHead = field(default_factory=NeuralSequenceHead)
    _falls: dict[int, _FallMemory] = field(default_factory=dict)
    _contacts: dict[tuple[int, int], _ContactMemory] = field(default_factory=dict)
    _history: dict[int, deque] = field(default_factory=dict)

    def update(self, samples: list[KinematicSample], moment: float) -> list[BehaviorReading]:
        """Advance every non-coasting sample and return one reading per track."""
        live_ids = {sample.track_id for sample in samples}
        readings: list[BehaviorReading] = []
        located = [sample for sample in samples if not sample.coasting and sample.hip_y is not None and sample.hip_x is not None]
        for sample in samples:
            if sample.coasting or sample.hip_y is None or sample.shoulder_y is None:
                memory = self._falls.get(sample.track_id)
                if memory is not None:
                    memory.t = None
                label = memory.label if memory is not None else "unknown"
                readings.append(BehaviorReading(track_id=sample.track_id, label=label))
                continue
            memory = self._falls.setdefault(sample.track_id, _FallMemory())
            label = memory.update(float(sample.hip_y), float(sample.shoulder_y), moment)
            history = self._history.setdefault(sample.track_id, deque(maxlen=HISTORY))
            if sample.torso_keypoints is not None:
                history.append(np.array(sample.torso_keypoints, copy=True))
            neural_label = None
            if self.neural.available and len(history) >= 2:
                neural_label = self.neural.predict(np.stack(list(history), axis=0))
            contact = self._contact(sample, located, moment)
            readings.append(
                BehaviorReading(
                    track_id=sample.track_id,
                    label=label,
                    neural_label=neural_label,
                    contact=contact,
                )
            )
        stale = [track_id for track_id in self._falls if track_id not in live_ids]
        for track_id in stale:
            self._falls.pop(track_id, None)
            self._history.pop(track_id, None)
        self._contacts = {
            key: gate
            for key, gate in self._contacts.items()
            if key[0] in live_ids and key[1] in live_ids
        }
        return readings

    def _contact(self, sample: KinematicSample, located: list[KinematicSample], moment: float) -> bool:
        if sample.wrist_xy is None or sample.hip_x is None or sample.hip_y is None:
            return False
        others = [other for other in located if other.track_id != sample.track_id and other.hip_x is not None and other.hip_y is not None]
        if not others:
            return False
        own = (float(sample.hip_x), float(sample.hip_y))
        other = min(
            others,
            key=lambda item: (item.hip_x - own[0]) ** 2 + (item.hip_y - own[1]) ** 2,  # type: ignore[operator]
        )
        # One memory per ordered observer so each wrist keeps its own speed.
        key = (sample.track_id, other.track_id)
        gate = self._contacts.setdefault(key, _ContactMemory())
        return gate.update(own, (float(other.hip_x), float(other.hip_y)), sample.wrist_xy, moment)
