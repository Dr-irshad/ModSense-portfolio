"""
ModSense — PUBLIC ARCHITECTURE SAMPLE
File: pipeline_core.py

Camera-fleet plumbing for an on-prem edge box: adaptive stride, confirm-N
frames, SQLite evidence, WebSocket segment fan-out.

Weights, customer RTSP URLs, and resident detector checkpoints are not in this
repository. Demo mode emits synthetic incidents so reviewers can see the
alert path without shipping models.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import struct
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("modsense.public.pipeline_core")

MAX_PARALLEL_CHANNELS = 24
MOCK_RTSP_URL = "rtsp://192.168.1.X/stream"
DB_PATH = Path("safety_logs.db")

FRAME_STRIDE_BASE = 2
CONFIRM_FRAMES = 3
SCORE_WINDOW = 8
SEGMENT_INIT = 1
SEGMENT_MEDIA = 2

# Pace the public mock at ~30 ticks/sec so confirm-window timing is readable.
TICK_SEC = 0.033
DEMO_PERIOD_FRAMES = 150  # ~5s between events per staggered camera
DEMO_HOLD_FRAMES = 10

# Same set as the public demo video. Fall is one resident slot, not the whole system.
# Fall is one module. It is not the product.
PUBLIC_MODULES: tuple[str, ...] = (
    "fights_aggression",
    "firearms",
    "vaping_smoking",
    "edged_weapons",
    "falls_medical",
    "intrusion",
    "unattended_bag",
    "theft",
    "fire_smoke",
    "abuse_patterns",
    "slip_trip_fall",
    "loitering",
)

MODULE_LABELS: dict[str, str] = {
    "fights_aggression": "Violence / physical incident",
    "firearms": "Firearm",
    "vaping_smoking": "Vape / cigarette",
    "edged_weapons": "Knife",
    "falls_medical": "Fall",
    "intrusion": "Intruder",
    "unattended_bag": "Abandoned object",
    "theft": "Theft",
    "fire_smoke": "Fire / smoke",
    "abuse_patterns": "Abuse pattern",
    "slip_trip_fall": "Slip-trip",
    "loitering": "Loitering",
}


def demo_mode_enabled() -> bool:
    return os.environ.get("MODSENSE_DEMO", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


# ===========================================================================
# Public transport schemas
# ===========================================================================

@dataclass(slots=True)
class DetectionBox:
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


@dataclass
class ModuleResult:
    module_id: str
    triggered: bool
    confidence: float
    boxes: list[DetectionBox] = field(default_factory=list)
    note: str = ""


@dataclass
class ChannelSpec:
    channel_id: int
    camera_name: str
    rtsp_url: str
    enabled: bool = True


# COCO-17 face and head joints: nose, eyes, ears. Body joints start at 5.
HEAD_KEYPOINT_INDEXES: tuple[int, ...] = (0, 1, 2, 3, 4)


@dataclass
class FrameBuffer:
    """Ephemeral raster plus optional normalized keypoints.

    Coordinates use the image frame: origin at the top-left, x to the right,
    y downward, both axes divided by the frame size when they come from a pose.
    ``pixels`` is row-major grayscale, length ``width * height``. The buffer
    is not written to SQLite.
    """

    width: int
    height: int
    pixels: bytearray
    keypoints: list[tuple[float, float]] | None = None


def apply_privacy_mask(buffer: FrameBuffer, *, enabled: bool = True) -> FrameBuffer:
    """Discard facial pixels and head keypoints before a buffer can be logged.

    When ``enabled`` is false the buffer is returned unchanged. Otherwise
    joints 0–4 are set to ``(0, 0)`` and their axis-aligned box, expanded by
    10 percent of the frame on each side, is filled with black. If no head
    joint is present, the top 18 percent of the frame is filled instead.
    The original face pixels are not copied into the incident log.
    """
    if not enabled:
        return buffer
    width = max(int(buffer.width), 1)
    height = max(int(buffer.height), 1)
    if len(buffer.pixels) < width * height:
        buffer.pixels.extend(b"\x00" * (width * height - len(buffer.pixels)))

    points: list[tuple[float, float]] = []
    if buffer.keypoints is not None:
        for index in HEAD_KEYPOINT_INDEXES:
            if index >= len(buffer.keypoints):
                continue
            x_norm, y_norm = buffer.keypoints[index]
            if x_norm <= 0.0 and y_norm <= 0.0:
                continue
            points.append((x_norm, y_norm))
            buffer.keypoints[index] = (0.0, 0.0)

    if points:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        pad_x = 0.10
        pad_y = 0.10
        x1 = max(0.0, min(xs) - pad_x)
        y1 = max(0.0, min(ys) - pad_y)
        x2 = min(1.0, max(xs) + pad_x)
        y2 = min(1.0, max(ys) + pad_y)
    else:
        x1, y1, x2, y2 = 0.0, 0.0, 1.0, 0.18

    left = max(0, min(width - 1, int(x1 * width)))
    right = max(left + 1, min(width, int(x2 * width)))
    top = max(0, min(height - 1, int(y1 * height)))
    bottom = max(top + 1, min(height, int(y2 * height)))
    for row in range(top, bottom):
        start = row * width + left
        buffer.pixels[start : start + (right - left)] = b"\x00" * (right - left)
    return buffer


def release_frame_pixels(buffer: FrameBuffer) -> None:
    """Drop the raster after masking so a log call cannot retain face pixels."""
    buffer.pixels = bytearray()


@dataclass
class MonitorConfig:
    site_code: str = "CAMPUS-DEMO-01"
    conf_thresh: float = 0.50
    confirm_frames: int = CONFIRM_FRAMES
    frame_stride: int = FRAME_STRIDE_BASE
    max_channels: int = MAX_PARALLEL_CHANNELS
    privacy_mask: bool = True
    enabled_modules: tuple[str, ...] = PUBLIC_MODULES
    channels: tuple[ChannelSpec, ...] = field(default_factory=tuple)

    @staticmethod
    def mock_vlan_grid(n: int = MAX_PARALLEL_CHANNELS) -> "MonitorConfig":
        n = max(1, min(n, MAX_PARALLEL_CHANNELS))
        channels = tuple(
            ChannelSpec(
                channel_id=i,
                camera_name=f"cam-{i:02d}",
                rtsp_url=MOCK_RTSP_URL,
            )
            for i in range(1, n + 1)
        )
        return MonitorConfig(channels=channels, max_channels=n)


# ===========================================================================
# Post-boundary plumbing (no model logic)
# ===========================================================================

def gate_boxes(boxes: list[DetectionBox], *, min_area: int = 400) -> list[DetectionBox]:
    """Cheap geometry gate before alert promotion. Production adds per-class rules."""
    return [box for box in boxes if box.area >= min_area]


def adaptive_stride(*, active_channels: int, base: int = FRAME_STRIDE_BASE) -> int:
    """Spread frame work across lanes so the API thread stays unlocked."""
    if active_channels <= 4:
        return base
    return min(base + (active_channels // 4), 8)


def public_label(module_id: str) -> str:
    return MODULE_LABELS.get(module_id, module_id.replace("_", " "))


# ===========================================================================
# Inference boundary — detector weights stay out of this repository
# ===========================================================================

def invoke_resident_model_slot(
    frame_handle: Any,
    modules: tuple[str, ...],
    *,
    channel_id: int,
    frame_idx: int,
) -> list[ModuleResult]:
    """Only public entry to the detector.

    Production injects YOLO / pose engines here. This repository never loads
    weights. When MODSENSE_DEMO=1 (default), a synthetic detection is rotated
    across cameras so the confirm → SQLite → WebSocket path is visible.
    """
    _ = frame_handle
    if demo_mode_enabled():
        return _demo_results(modules, channel_id=channel_id, frame_idx=frame_idx)
    return [
        ModuleResult(module_id=mid, triggered=False, confidence=0.0, note="weights-not-in-repo")
        for mid in modules
    ]


def _demo_results(
    modules: tuple[str, ...],
    *,
    channel_id: int,
    frame_idx: int,
) -> list[ModuleResult]:
    catalog = [mid for mid in PUBLIC_MODULES if mid in modules] or list(modules)
    if not catalog:
        return []

    # Stagger cameras so a 4-lane demo does not fire all at once.
    offset = (channel_id - 1) * (DEMO_PERIOD_FRAMES // 4)
    phase = (frame_idx + offset) % DEMO_PERIOD_FRAMES
    cycle = (frame_idx + offset) // DEMO_PERIOD_FRAMES
    winner_id = catalog[(channel_id - 1 + cycle) % len(catalog)]
    active = phase < DEMO_HOLD_FRAMES

    results: list[ModuleResult] = []
    for mid in modules:
        if active and mid == winner_id:
            conf = 0.78 + ((channel_id + cycle) % 5) * 0.03
            label = public_label(mid)
            box = DetectionBox(
                class_name=label,
                confidence=conf,
                x1=80 + channel_id * 8,
                y1=60,
                x2=360,
                y2=420,
            )
            results.append(
                ModuleResult(
                    module_id=mid,
                    triggered=True,
                    confidence=conf,
                    boxes=[box],
                    note="demo-synthetic",
                )
            )
        else:
            results.append(
                ModuleResult(
                    module_id=mid,
                    triggered=False,
                    confidence=0.0,
                    note="demo-idle",
                )
            )
    return results


# ===========================================================================
# Local SQLite schema (on-premises evidence log)
# ===========================================================================

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    video_path TEXT,
    module_id TEXT,
    camera_name TEXT,
    channel_id INTEGER
);
"""


def init_db(path: Path = DB_PATH) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute(SCHEMA_SQL)
        for col, ddl in (
            ("module_id", "ALTER TABLE incidents ADD COLUMN module_id TEXT"),
            ("camera_name", "ALTER TABLE incidents ADD COLUMN camera_name TEXT"),
            ("channel_id", "ALTER TABLE incidents ADD COLUMN channel_id INTEGER"),
        ):
            cols = {row[1] for row in conn.execute("PRAGMA table_info(incidents)")}
            if col not in cols:
                conn.execute(ddl)
        conn.commit()


def log_incident(
    *,
    label: str,
    confidence: float,
    module_id: str,
    camera_name: str,
    channel_id: int = 0,
    video_path: str = "",
    db_path: Path = DB_PATH,
    timestamp: str | None = None,
) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO incidents "
            "(timestamp, label, confidence, video_path, module_id, camera_name, channel_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                timestamp
                or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                label,
                float(confidence),
                video_path or None,
                module_id,
                camera_name or None,
                int(channel_id),
            ),
        )
        conn.commit()


# ===========================================================================
# Per-channel daemon worker
# ===========================================================================

class ChannelWorker:
    def __init__(
        self,
        spec: ChannelSpec,
        config: MonitorConfig,
        on_segment: Callable[[bytes], None] | None,
        on_alert: Callable[[dict[str, Any]], None] | None,
        stop_event: threading.Event,
    ) -> None:
        self.spec = spec
        self.config = config
        self._on_segment = on_segment
        self._on_alert = on_alert
        self._stop = stop_event
        self._thread: threading.Thread | None = None
        self._frame_count = 0
        self._alert_streak = 0
        self._scores: deque[float] = deque(maxlen=SCORE_WINDOW)
        self._lock = threading.Lock()
        self._cooldown = 0

    @property
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "channel_id": self.spec.channel_id,
                "camera_name": self.spec.camera_name,
                "rtsp_url": self.spec.rtsp_url,
                "frame_count": self._frame_count,
                "alert_streak": self._alert_streak,
                "peak_score": round(max(self._scores) if self._scores else 0.0, 4),
                "alive": bool(self._thread and self._thread.is_alive()),
            }

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run,
            name=f"modsense-ch-{self.spec.channel_id:02d}",
            daemon=True,
        )
        self._thread.start()

    def join(self, timeout: float = 0.5) -> None:
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _push_segment(self, kind: int, payload: bytes) -> None:
        if not self._on_segment:
            return
        self._on_segment(struct.pack("!BI", kind, len(payload)) + payload)

    def _run(self) -> None:
        stride = adaptive_stride(active_channels=max(1, self.config.max_channels))
        self._push_segment(SEGMENT_INIT, f"init-ch-{self.spec.channel_id}".encode())
        idx = 0
        while not self._stop.is_set():
            idx += 1
            frame_handle = None

            with self._lock:
                self._frame_count = idx
                if self._cooldown > 0:
                    self._cooldown -= 1

            if idx % stride == 0:
                if isinstance(frame_handle, FrameBuffer) and self.config.privacy_mask:
                    frame_handle = apply_privacy_mask(frame_handle, enabled=True)
                results = invoke_resident_model_slot(
                    frame_handle,
                    self.config.enabled_modules,
                    channel_id=self.spec.channel_id,
                    frame_idx=idx,
                )
                for result in results:
                    result.boxes = gate_boxes(result.boxes)
                    if result.boxes:
                        result.confidence = max(b.confidence for b in result.boxes)
                        result.triggered = result.confidence >= self.config.conf_thresh

                peak = max((r.confidence for r in results), default=0.0)
                triggered = [r for r in results if r.triggered]
                with self._lock:
                    self._scores.append(peak)
                    self._alert_streak = self._alert_streak + 1 if triggered else 0
                    streak = self._alert_streak
                    cooling = self._cooldown > 0

                if streak >= self.config.confirm_frames and triggered and not cooling:
                    winner = max(triggered, key=lambda r: r.confidence)
                    self._emit_incident(winner)
                    with self._lock:
                        self._alert_streak = 0
                        self._cooldown = 90
                if isinstance(frame_handle, FrameBuffer):
                    release_frame_pixels(frame_handle)

            if idx % 30 == 0:
                self._push_segment(
                    SEGMENT_MEDIA,
                    f"ch-{self.spec.channel_id}-f{idx}".encode(),
                )

            time.sleep(TICK_SEC)

    def _emit_incident(self, winner: ModuleResult) -> None:
        label = public_label(winner.module_id)
        log_incident(
            label=label,
            confidence=winner.confidence,
            module_id=winner.module_id,
            camera_name=self.spec.camera_name,
            channel_id=self.spec.channel_id,
            video_path=f"incidents/ch{self.spec.channel_id:02d}/{winner.module_id}.mp4",
        )
        payload = {
            "channel_id": self.spec.channel_id,
            "camera_name": self.spec.camera_name,
            "module_id": winner.module_id,
            "label": label,
            "confidence": round(float(winner.confidence), 3),
            "note": winner.note,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        logger.info(
            "INCIDENT ch=%02d %s %.0f%%",
            self.spec.channel_id,
            label,
            winner.confidence * 100,
        )
        if self._on_alert:
            self._on_alert(payload)


# ===========================================================================
# Fleet supervisor (≤ 24 parallel VLAN lanes)
# ===========================================================================

class MonitorPipeline:
    """Multi-thread camera fleet supervisor for the public architecture spec."""

    def __init__(
        self,
        on_segment: Callable[[bytes], None] | None = None,
        on_alert: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._on_segment = on_segment
        self._on_alert = on_alert
        self._stop = threading.Event()
        self._config: MonitorConfig | None = None
        self._workers: list[ChannelWorker] = []
        self._started_at = 0.0
        self._pool: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return any(w.snapshot.get("alive") for w in self._workers)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            workers = [w.snapshot for w in self._workers]
            cfg = self._config
        return {
            "running": self.running,
            "demo_mode": demo_mode_enabled(),
            "privacy_mask": cfg.privacy_mask if cfg else True,
            "site_code": cfg.site_code if cfg else None,
            "modules": list(cfg.enabled_modules) if cfg else list(PUBLIC_MODULES),
            "channel_count": len(workers),
            "max_channels": MAX_PARALLEL_CHANNELS,
            "frame_count": sum(int(w["frame_count"]) for w in workers),
            "alert_streak": max((int(w["alert_streak"]) for w in workers), default=0),
            "peak_score": max((float(w["peak_score"]) for w in workers), default=0.0),
            "uptime_sec": round(time.monotonic() - self._started_at, 2)
            if self._started_at
            else 0.0,
            "channels": workers,
        }

    def start(self, config: MonitorConfig | None = None) -> None:
        self.stop()
        cfg = config or MonitorConfig.mock_vlan_grid(4)
        if not cfg.channels:
            cfg = MonitorConfig.mock_vlan_grid(cfg.max_channels)
        if len(cfg.channels) > MAX_PARALLEL_CHANNELS:
            raise ValueError(
                f"channel cap exceeded: {len(cfg.channels)} > {MAX_PARALLEL_CHANNELS}"
            )

        self._config = cfg
        self._stop.clear()
        self._started_at = time.monotonic()
        init_db()

        workers = [
            ChannelWorker(spec, cfg, self._on_segment, self._on_alert, self._stop)
            for spec in cfg.channels
            if spec.enabled
        ]
        with self._lock:
            self._workers = workers

        self._pool = ThreadPoolExecutor(
            max_workers=min(8, max(1, len(workers))),
            thread_name_prefix="modsense-boot",
        )
        for worker in workers:
            self._pool.submit(worker.start)

        logger.info(
            "fleet started site=%s channels=%s demo=%s",
            cfg.site_code,
            len(workers),
            demo_mode_enabled(),
        )

    def stop(self) -> None:
        self._stop.set()
        for worker in list(self._workers):
            worker.join(timeout=0.5)
        with self._lock:
            self._workers = []
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        logger.info("fleet stopped")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pipe = MonitorPipeline()
    pipe.start(MonitorConfig.mock_vlan_grid(4))
    try:
        time.sleep(8.0)
        print(pipe.snapshot())
    finally:
        pipe.stop()


if __name__ == "__main__":
    main()
