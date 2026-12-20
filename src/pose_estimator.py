"""Markerless 2D pose estimation for a single RGB frame.

The detector is an Ultralytics pose checkpoint (COCO-17). Letterbox padding is
removed before any joint is treated as an original-image coordinate. TensorRT
is used when an engine file and the ``tensorrt`` package are both available;
otherwise the same checkpoint is loaded with PyTorch.

This module is the reviewer entry point and loads only the file it is given.
It does not load FaceNet.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger("modsense.pose_estimator")

# COCO keypoint order used by Ultralytics pose models.
COCO_17: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

NOSE = 0
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

# Skeleton edges for visualization. Index pairs follow COCO_17.
COCO_17_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


@dataclass(frozen=True)
class LetterboxMeta:
    """Padding applied when a frame is resized into the network input.

    ``gain`` is the uniform scale from the original image into the unpadded
    resize. ``pad_x`` and ``pad_y`` are the left and top bars in network pixels.
    This matches Ultralytics ``LetterBox`` with optional stride alignment.
    """

    gain: float
    pad_x: float
    pad_y: float
    input_h: int
    input_w: int
    orig_h: int
    orig_w: int


@dataclass(frozen=True)
class PoseInstance:
    """One person in original-image pixels.

    ``keypoints`` has shape ``(17, 3)``: x, y, and per-joint confidence.
    Coordinates are on the frame that was passed to ``predict``, after
    letterbox removal.
    """

    box_xyxy: tuple[float, float, float, float]
    confidence: float
    keypoints: np.ndarray
    backend: str


def letterbox_params(
    orig_h: int,
    orig_w: int,
    input_size: int = 640,
    stride: int = 32,
    auto: bool = True,
    scaleup: bool = True,
) -> LetterboxMeta:
    """Compute the letterbox that Ultralytics applies before the network.

    Worked example: a 720x1280 frame into a 640 input, ``stride=32``, ``auto=True``.

    * gain = min(640/720, 640/1280) = 0.5
    * unpadded size = 640 x 360
    * leftover padding = 0 x 280, then ``280 % 32 = 24``, split to each side
    * ``pad_x = 0``, ``pad_y = 12``

    A network point ``(100, 62)`` maps back to original ``(200, 100)``.
    """
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError("original frame size must be positive")
    if input_size <= 0:
        raise ValueError("input_size must be positive")
    gain = min(input_size / float(orig_h), input_size / float(orig_w))
    if not scaleup:
        gain = min(gain, 1.0)
    new_w = int(round(orig_w * gain))
    new_h = int(round(orig_h * gain))
    pad_w = float(input_size - new_w)
    pad_h = float(input_size - new_h)
    if auto:
        pad_w = float(pad_w % stride)
        pad_h = float(pad_h % stride)
    return LetterboxMeta(
        gain=gain,
        pad_x=pad_w / 2.0,
        pad_y=pad_h / 2.0,
        input_h=input_size,
        input_w=input_size,
        orig_h=int(orig_h),
        orig_w=int(orig_w),
    )


def unscale_letterbox(
    coords: np.ndarray,
    meta: LetterboxMeta,
    *,
    clip_width: int | None = None,
    clip_height: int | None = None,
) -> np.ndarray:
    """Map letterboxed network pixels back onto the original image.

    ``coords`` is ``(..., 2)`` for points or ``(..., 4)`` for ``xyxy`` boxes.
    Both box corners lose the same pad, then the gain is divided out:

    ``x_orig = (x_net - pad_x) / gain``, ``y_orig = (y_net - pad_y) / gain``.

    Ultralytics ``Results.keypoints.xy`` is already in original-image pixels.
    Call this only for tensors that are still in network input space.
    """
    arr = np.asarray(coords, dtype=np.float64).copy()
    if arr.ndim < 1 or arr.shape[-1] not in (2, 4):
        raise ValueError("coords last dimension must be 2 (xy) or 4 (xyxy)")
    if meta.gain == 0.0:
        raise ValueError("letterbox gain must be non-zero")
    arr[..., 0] = (arr[..., 0] - meta.pad_x) / meta.gain
    arr[..., 1] = (arr[..., 1] - meta.pad_y) / meta.gain
    if arr.shape[-1] == 4:
        arr[..., 2] = (arr[..., 2] - meta.pad_x) / meta.gain
        arr[..., 3] = (arr[..., 3] - meta.pad_y) / meta.gain
    if clip_width is not None:
        arr[..., 0] = np.clip(arr[..., 0], 0.0, float(clip_width))
        if arr.shape[-1] == 4:
            arr[..., 2] = np.clip(arr[..., 2], 0.0, float(clip_width))
    if clip_height is not None:
        arr[..., 1] = np.clip(arr[..., 1], 0.0, float(clip_height))
        if arr.shape[-1] == 4:
            arr[..., 3] = np.clip(arr[..., 3], 0.0, float(clip_height))
    return arr


def extract_coco17(
    xy: np.ndarray,
    confidence: np.ndarray | None = None,
    letterbox: LetterboxMeta | None = None,
    *,
    clip_width: int | None = None,
    clip_height: int | None = None,
) -> np.ndarray:
    """Return one person as a ``(17, 3)`` array of x, y, confidence.

    ``xy`` is ``(17, 2)`` or ``(17, 3)``. When ``letterbox`` is provided, x and y
    are network-input pixels and are unscaled. When it is omitted, x and y are
    already on the original image (the Ultralytics ``keypoints.xy`` case).
    """
    raw = np.asarray(xy, dtype=np.float64)
    if raw.shape == (17, 3):
        points = raw[:, :2]
        joint_conf = raw[:, 2] if confidence is None else np.asarray(confidence, dtype=np.float64)
    elif raw.shape == (17, 2):
        points = raw
        joint_conf = (
            np.ones(17, dtype=np.float64)
            if confidence is None
            else np.asarray(confidence, dtype=np.float64)
        )
    else:
        raise ValueError(f"expected COCO-17 keypoints, got shape {raw.shape}")
    joint_conf = np.asarray(joint_conf, dtype=np.float64).reshape(17)
    if letterbox is not None:
        points = unscale_letterbox(points, letterbox)
    if clip_width is not None:
        points[:, 0] = np.clip(points[:, 0], 0.0, float(clip_width))
    if clip_height is not None:
        points[:, 1] = np.clip(points[:, 1], 0.0, float(clip_height))
    out = np.concatenate([points, joint_conf.reshape(17, 1)], axis=1)
    return out.astype(np.float64, copy=False)


def tensorrt_importable() -> bool:
    """True when the TensorRT Python package imports. Import failure is a fallback."""
    try:
        import tensorrt  # noqa: F401
    except Exception:
        return False
    return True


def resolve_pose_files(weights: Path) -> tuple[Path | None, Path | None]:
    """Return ``(pytorch_checkpoint, tensorrt_engine)`` for files that exist.

    A ``yolox_pose.pt`` argument also looks for ``yolox_pose_fp16.engine`` in the
    same directory. That is the pose engine filename.
    """
    path = Path(weights)
    pt: Path | None = None
    engine: Path | None = None
    if path.suffix.lower() == ".engine":
        engine = path if path.is_file() else None
        sibling = path.with_suffix(".pt")
        pt = sibling if sibling.is_file() else None
    else:
        pt = path if path.is_file() else None
        named = path.parent / "yolox_pose_fp16.engine"
        sibling = path.with_suffix(".engine")
        if path.name == "yolox_pose.pt" and named.is_file():
            engine = named
        elif sibling.is_file():
            engine = sibling
    return pt, engine


def choose_pose_backend(pt: Path | None, engine: Path | None) -> str:
    """Prefer TensorRT when an engine file and the package are both present.

    This function is pose-only. It does not apply a FaceNet memory budget.
    """
    if engine is not None and engine.is_file() and tensorrt_importable():
        return "tensorrt"
    if pt is not None and pt.is_file():
        return "pytorch"
    if engine is not None and engine.is_file():
        return "unavailable"
    return "unavailable"


def _select_device() -> str:
    """Use CUDA when a one-element probe succeeds. Otherwise stay on CPU."""
    try:
        import torch
    except Exception:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    try:
        torch.cuda.empty_cache()
        probe = torch.zeros(1, device="cuda")
        del probe
        torch.cuda.synchronize()
        return "cuda"
    except Exception:
        return "cpu"


def _to_numpy(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()  # type: ignore[union-attr]
    return np.asarray(value)


class PoseEstimator:
    """Run COCO-17 pose on BGR frames from OpenCV.

    Parameters
    ----------
    weights:
        ``.pt`` checkpoint or ``.engine`` plan. Relative paths are the caller's.
    conf:
        Box confidence passed to Ultralytics. The library default is 0.25.
    imgsz:
        Square network size used to document letterbox removal. Ultralytics
        still owns the resize inside ``predict``.
    """

    def __init__(self, weights: Path | str, conf: float = 0.25, imgsz: int = 640) -> None:
        self.weights = Path(weights)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.backend = "unavailable"
        self.device = "cpu"
        self._model: object | None = None
        self._warned_no_keypoints = False

    def load(self) -> str:
        """Load TensorRT when it can run the engine, otherwise PyTorch."""
        pt, engine = resolve_pose_files(self.weights)
        backend = choose_pose_backend(pt, engine)
        if backend == "unavailable":
            raise FileNotFoundError(
                f"No pose weights at {self.weights}. Place a COCO-17 checkpoint "
                "in weights/ (yolox_pose.pt) or pass --weights. "
                "TensorRT plans need the tensorrt package; otherwise use the .pt file."
            )
        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise RuntimeError("ultralytics is required to load pose weights") from exc

        self.device = _select_device()
        if backend == "tensorrt":
            try:
                self._model = YOLO(str(engine))
                self.backend = "tensorrt"
                logger.info("Pose backend tensorrt (%s)", engine)
                return self.backend
            except Exception:
                logger.warning("TensorRT pose engine failed to open; trying PyTorch", exc_info=True)
                if pt is None:
                    raise
        if pt is None:
            raise FileNotFoundError(f"PyTorch pose checkpoint is missing for {self.weights}")
        self._model = YOLO(str(pt))
        self.backend = "pytorch"
        logger.info("Pose backend pytorch (%s) on %s", pt, self.device)
        return self.backend

    def predict(self, frame: np.ndarray) -> list[PoseInstance]:
        """Detect people and return COCO-17 joints in original-frame pixels."""
        if self._model is None:
            self.load()
        if frame is None or not hasattr(frame, "shape") or frame.ndim < 2:
            return []
        height, width = int(frame.shape[0]), int(frame.shape[1])
        results = self._predict(frame)
        people: list[PoseInstance] = []
        for result in results or []:
            people.extend(self._people_from_result(result, width, height))
        return people

    def _predict(self, frame: np.ndarray) -> object:
        assert self._model is not None
        kwargs = dict(
            source=frame,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        model = self._model
        predict = model.predict  # type: ignore[attr-defined]
        if self.device == "cuda" and self.backend == "pytorch":
            import torch

            try:
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    return predict(**kwargs)
            except Exception:
                self.device = "cpu"
                kwargs["device"] = "cpu"
        try:
            import torch

            with torch.inference_mode():
                return predict(**kwargs)
        except Exception:
            return predict(**kwargs)

    def _people_from_result(self, result: object, width: int, height: int) -> list[PoseInstance]:
        keypoints = getattr(result, "keypoints", None)
        boxes = getattr(result, "boxes", None)
        if keypoints is None or boxes is None:
            if not self._warned_no_keypoints:
                logger.warning("Checkpoint returned no keypoints. A COCO-17 pose model is required.")
                self._warned_no_keypoints = True
            return []
        xy = getattr(keypoints, "xy", None)
        if xy is None:
            return []
        # Ultralytics scale_boxes / scale_coords already removed the letterbox.
        points = _to_numpy(xy)
        joint_conf = getattr(keypoints, "conf", None)
        conf_arr = None if joint_conf is None else _to_numpy(joint_conf)
        xyxy = getattr(boxes, "xyxy", None)
        box_conf = getattr(boxes, "conf", None)
        if xyxy is None:
            return []
        boxes_np = _to_numpy(xyxy)
        scores = np.ones(len(boxes_np), dtype=np.float64) if box_conf is None else _to_numpy(box_conf).reshape(-1)
        count = min(len(points), len(boxes_np), len(scores))
        people: list[PoseInstance] = []
        for index in range(count):
            person_xy = points[index]
            if person_xy.shape[0] != 17 or person_xy.shape[-1] < 2:
                continue
            person_conf = None if conf_arr is None else conf_arr[index]
            coco = extract_coco17(
                person_xy[:, :2],
                person_conf,
                letterbox=None,
                clip_width=width,
                clip_height=height,
            )
            x1, y1, x2, y2 = (float(v) for v in boxes_np[index][:4])
            people.append(
                PoseInstance(
                    box_xyxy=(x1, y1, x2, y2),
                    confidence=float(scores[index]),
                    keypoints=coco,
                    backend=self.backend,
                )
            )
        return people
