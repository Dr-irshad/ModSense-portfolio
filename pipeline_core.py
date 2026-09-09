"""
================================================================================
Project ModSense — PUBLIC CONCEPT SPEC (Sanitized)
File: pipeline_core.py
Status: SAFETY-AUDITED — plumbing only
================================================================================

Attestation:
  • No API tokens, secrets, or vendor credentials
  • No weight filenames (.pt / .onnx / .engine) or model loaders
  • No live institutional names or production host inventory
  • No deep-learning inference — sealed behind encrypted placeholder only
================================================================================
"""

from __future__ import annotations

import logging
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

# ---------------------------------------------------------------------------
# Standardized public mock constants (NOT a real deployment map)
# ---------------------------------------------------------------------------
MAX_PARALLEL_CHANNELS = 24
# Literal placeholder — does not resolve to a live camera inventory.
MOCK_RTSP_URL = "rtsp://192.168.1.X/stream"
DB_PATH = Path("safety_logs.db")

# Demo plumbing knobs (orchestration fairness only)
FRAME_STRIDE_BASE = 2
CONFIRM_FRAMES = 3
SCORE_WINDOW = 8
SEGMENT_INIT = 1
SEGMENT_MEDIA = 2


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


@dataclass
class MonitorConfig:
    site_code: str = "CAMPUS-DEMO-01"
    conf_thresh: float = 0.50
    confirm_frames: int = CONFIRM_FRAMES
    frame_stride: int = FRAME_STRIDE_BASE
    max_channels: int = MAX_PARALLEL_CHANNELS
    # Generic module slots — not private product taxonomy identifiers.
    enabled_modules: tuple[str, ...] = (
        "module_alpha",
        "module_bravo",
        "module_charlie",
        "module_delta",
        "module_echo",
    )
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
# Post-boundary plumbing helpers (no model logic)
# ===========================================================================

def passthrough_boxes(boxes: list[DetectionBox]) -> list[DetectionBox]:
    """Public-safe no-op gate.

    # [PROPRIETARY MODEL RESIDENT LAYER - ENCRYPTED]
    # Production false-positive / geometry policy remains outside this repository.
    """
    return list(boxes)


def adaptive_stride(*, active_channels: int, base: int = FRAME_STRIDE_BASE) -> int:
    """Spread frame work across lanes so the API thread stays unlocked."""
    if active_channels <= 4:
        return base
    return min(base + (active_channels // 4), 8)


# ===========================================================================
# Sealed AI boundary — INTELLECTUAL PROPERTY LOCK
# ===========================================================================

def invoke_resident_model_slot(
    frame_handle: Any,
    modules: tuple[str, ...],
    *,
    channel_id: int,
) -> list[ModuleResult]:
    """Only public entry to the resident model plane.

    # [PROPRIETARY MODEL RESIDENT LAYER - ENCRYPTED]
    #
    # This repository never initializes neural networks, never loads weight
    # artifacts, and never executes detector forward passes. Licensed on-prem
    # engines are injected behind this comment in private deployments only.
    """
    # [PROPRIETARY MODEL RESIDENT LAYER - ENCRYPTED]
    _ = (frame_handle, channel_id)
    return [
        ModuleResult(
            module_id=mid,
            triggered=False,
            confidence=0.0,
            note="public-stub",
        )
        for mid in modules
    ]


# ===========================================================================
# Local SQLite schema (on-premises evidence log)
# ===========================================================================

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS incidents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp     TEXT    NOT NULL,
    label         TEXT    NOT NULL,
    confidence    REAL    NOT NULL,
    video_path    TEXT,
    module_id     TEXT,
    camera_name   TEXT,
    channel_id    INTEGER
);
"""


def init_db(path: Path = DB_PATH) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute(SCHEMA_SQL)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(incidents)")}
        # Backward-compatible rename from older public drafts.
        if "detection_id" in cols and "module_id" not in cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN module_id TEXT")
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
) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO incidents "
            "(timestamp, label, confidence, video_path, module_id, camera_name, channel_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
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
            frame_handle = None  # public demo: no live decoder attached

            with self._lock:
                self._frame_count = idx

            results: list[ModuleResult] = []
            if idx % stride == 0:
                # [PROPRIETARY MODEL RESIDENT LAYER - ENCRYPTED]
                results = invoke_resident_model_slot(
                    frame_handle,
                    self.config.enabled_modules,
                    channel_id=self.spec.channel_id,
                )
                for result in results:
                    result.boxes = passthrough_boxes(result.boxes)
                    if result.boxes:
                        result.confidence = max(b.confidence for b in result.boxes)
                        result.triggered = result.confidence >= self.config.conf_thresh

            peak = max((r.confidence for r in results), default=0.0)
            with self._lock:
                self._scores.append(peak)

            triggered = [r for r in results if r.triggered]
            self._alert_streak = self._alert_streak + 1 if triggered else 0

            if self._alert_streak >= self.config.confirm_frames and triggered:
                winner = max(triggered, key=lambda r: r.confidence)
                self._emit_incident(winner)
                self._alert_streak = 0

            if idx % 30 == 0:
                self._push_segment(
                    SEGMENT_MEDIA,
                    f"ch-{self.spec.channel_id}-f{idx}".encode(),
                )

            time.sleep(0.033)

    def _emit_incident(self, winner: ModuleResult) -> None:
        label = winner.module_id.replace("_", " ")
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
            "confidence": winner.confidence,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        logger.info("INCIDENT ch=%02d %s", self.spec.channel_id, label)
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
        return {
            "running": self.running,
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
        cfg = config or MonitorConfig.mock_vlan_grid(MAX_PARALLEL_CHANNELS)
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

        logger.info("fleet started site=%s channels=%s", cfg.site_code, len(workers))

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
        time.sleep(2.0)
        print(pipe.snapshot())
    finally:
        pipe.stop()


if __name__ == "__main__":
    main()
