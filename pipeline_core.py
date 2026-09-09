"""
ModSense — pipeline_core.py (sanitized portfolio showcase)

High-throughput capture → validate → confirm → persist worker.
Mirrors the private MonitorPipeline threading model without proprietary
weights, customer paths, or cloud credentials.

Architecture:
  daemon thread  →  infer cadence  →  edge validators (<10ms)
                 →  temporal confirm  →  SQLite + clip sidecar
                 →  segment callback (thread-safe bridge to FastAPI)
"""

from __future__ import annotations

import logging
import sqlite3
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("modsense.pipeline_core")

# --- Tunables (env-equivalent defaults from production) -------------------
INFER_EVERY_N = 2
CONFIRM_FRAMES = 3
SMOOTH_WINDOW = 8
EDGE_VALIDATION_BUDGET_MS = 10.0
DB_PATH = Path("safety_logs.db")
SEGMENT_INIT = 1
SEGMENT_MEDIA = 2


# ---------------------------------------------------------------------------
# Lightweight detection schemas (public stand-ins for production dataclasses)
# ---------------------------------------------------------------------------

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

    @property
    def aspect(self) -> float:
        h = max(1, self.y2 - self.y1)
        return (self.x2 - self.x1) / h


@dataclass
class ModuleResult:
    detection_id: str
    triggered: bool
    confidence: float
    boxes: list[DetectionBox] = field(default_factory=list)
    note: str = ""


@dataclass
class MonitorConfig:
    source_label: str = "webcam"
    camera_name: str = "cam-01"
    conf_thresh: float = 0.45
    enabled_modules: tuple[str, ...] = (
        "fights_aggression",
        "edged_weapons",
        "falls_medical",
        "fire_smoke",
        "vaping_smoking",
    )
    confirm_frames: int = CONFIRM_FRAMES
    infer_every_n: int = INFER_EVERY_N


# ---------------------------------------------------------------------------
# Edge validators — intentionally CPU-cheap (<10ms design budget)
# ---------------------------------------------------------------------------

def edge_validate_boxes(
    boxes: list[DetectionBox],
    *,
    min_area: int = 400,
    max_aspect: float = 6.0,
    min_conf: float = 0.12,
) -> list[DetectionBox]:
    """Geometry + confidence gate before alert promotion.

    Production runs equivalent filters (fall lying-pose, weapon hand-scale,
    vape pencil rejection, violence pair contact) in under EDGE_VALIDATION_BUDGET_MS.
    """
    t0 = time.perf_counter()
    kept: list[DetectionBox] = []
    for box in boxes:
        if box.confidence < min_conf:
            continue
        if box.area < min_area:
            continue
        if box.aspect > max_aspect or box.aspect < (1.0 / max_aspect):
            continue
        kept.append(box)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if elapsed_ms > EDGE_VALIDATION_BUDGET_MS:
        logger.warning("edge validation exceeded budget: %.2fms", elapsed_ms)
    return kept


def effective_infer_every(*, ready_engine_count: int) -> int:
    """Scale skip cadence when multiple engines share one worker thread."""
    base = INFER_EVERY_N
    if ready_engine_count <= 1:
        return base
    return min(base + (ready_engine_count - 1), 8)


# ---------------------------------------------------------------------------
# Mock inference slot (proprietary models stay private)
# ---------------------------------------------------------------------------

def run_inference_frame(frame: Any, modules: tuple[str, ...]) -> list[ModuleResult]:
    """Single-frame multi-module inference entrypoint.

    # [PROPRIETARY WORK] Your custom YOLOv8 model inference runs here locally
    #
    # In production this dispatches through DetectorRouter:
    #   - local Ultralytics YOLO engines (violence / weapons / vape / fall / fire)
    #   - optional remote Roboflow worker thread (non-blocking sticky last-result)
    #   - staggered scheduling when >2 engines are ready
    #
    # Portfolio mode returns an empty result set so reviewers can study
    # threading, confirmation, and persistence without shipping weights.
    """
    _ = (frame, modules)
    return [
        ModuleResult(detection_id=mid, triggered=False, confidence=0.0)
        for mid in modules
    ]


# ---------------------------------------------------------------------------
# SQLite incident archive
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS incidents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp     TEXT    NOT NULL,
    label         TEXT    NOT NULL,
    confidence    REAL    NOT NULL,
    video_path    TEXT,
    detection_id  TEXT,
    camera_name   TEXT
);
"""


def init_db(path: Path = DB_PATH) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute(SCHEMA_SQL)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(incidents)")}
        if "detection_id" not in cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN detection_id TEXT")
        if "camera_name" not in cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN camera_name TEXT")
        conn.commit()


def log_incident(
    *,
    label: str,
    confidence: float,
    detection_id: str,
    camera_name: str,
    video_path: str = "",
    db_path: Path = DB_PATH,
) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO incidents "
            "(timestamp, label, confidence, video_path, detection_id, camera_name) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                label,
                float(confidence),
                video_path or None,
                detection_id,
                camera_name or None,
            ),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Monitor pipeline — daemon worker
# ---------------------------------------------------------------------------

class MonitorPipeline:
    """Capture / infer / validate / confirm off the UI thread.

    Matches production lifecycle:
      start() → daemon Thread(_run) → stop() with short join (UI never freezes)
    """

    def __init__(
        self,
        on_segment: Callable[[bytes], None] | None = None,
        on_alert: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._on_segment = on_segment
        self._on_alert = on_alert
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._config: MonitorConfig | None = None
        self._started_at = 0.0
        self._frame_count = 0
        self._score_window: deque[float] = deque(maxlen=SMOOTH_WINDOW)
        self._alert_streak = 0
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            peak = max(self._score_window) if self._score_window else 0.0
            return {
                "running": self.running,
                "frame_count": self._frame_count,
                "alert_streak": self._alert_streak,
                "peak_score": round(peak, 4),
                "uptime_sec": round(time.monotonic() - self._started_at, 2)
                if self._started_at
                else 0.0,
            }

    def start(self, config: MonitorConfig | None = None) -> None:
        self.stop()
        self._config = config or MonitorConfig()
        self._stop.clear()
        self._started_at = time.monotonic()
        self._frame_count = 0
        self._alert_streak = 0
        self._score_window.clear()
        init_db()
        self._thread = threading.Thread(
            target=self._run,
            name="modsense-monitor",
            daemon=True,
        )
        self._thread.start()
        logger.info("pipeline started modules=%s", self._config.enabled_modules)

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            # Short join only — never block the UI / FastAPI event loop.
            thread.join(timeout=0.75)
            if thread.is_alive():
                logger.warning("monitor thread still exiting; abandoned for responsiveness")

    def _push_segment(self, kind: int, payload: bytes) -> None:
        """Pack kind+length header then hand off to the async stream server."""
        if not self._on_segment:
            return
        packet = struct.pack("!BI", kind, len(payload)) + payload
        self._on_segment(packet)

    def _run(self) -> None:
        cfg = self._config
        if cfg is None:
            return
        try:
            self._run_loop(cfg)
        except Exception:  # noqa: BLE001 — surface worker death without killing host
            logger.exception("monitor pipeline crashed")
        finally:
            with self._lock:
                pass
            logger.info("pipeline worker exited frames=%s", self._frame_count)

    def _run_loop(self, cfg: MonitorConfig) -> None:
        """Core high-throughput loop (frame source mocked for portfolio)."""
        infer_every = effective_infer_every(ready_engine_count=len(cfg.enabled_modules))
        frame_idx = 0

        # Emit a synthetic init segment so WebSocket clients can attach.
        self._push_segment(SEGMENT_INIT, b"modsense-fmp4-init-placeholder")

        while not self._stop.is_set():
            # Portfolio: no OpenCV capture — tick as a paced producer.
            # Production: VideoSource.read() → BGR ndarray here.
            frame = None  # placeholder frame handle
            frame_idx += 1

            with self._lock:
                self._frame_count = frame_idx

            results: list[ModuleResult] = []
            if frame_idx % infer_every == 0:
                results = run_inference_frame(frame, cfg.enabled_modules)
                for result in results:
                    result.boxes = edge_validate_boxes(result.boxes)
                    if result.boxes:
                        result.confidence = max(b.confidence for b in result.boxes)
                        result.triggered = result.confidence >= cfg.conf_thresh

            peak = max((r.confidence for r in results), default=0.0)
            with self._lock:
                self._score_window.append(peak)

            triggered = [r for r in results if r.triggered]
            if triggered:
                self._alert_streak += 1
            else:
                self._alert_streak = 0

            if self._alert_streak >= cfg.confirm_frames and triggered:
                winner = max(triggered, key=lambda r: r.confidence)
                self._emit_incident(cfg, winner)
                self._alert_streak = 0  # cooldown after clip open

            # Media segment heartbeat for fan-out demos
            if frame_idx % 15 == 0:
                self._push_segment(SEGMENT_MEDIA, f"frame-{frame_idx}".encode())

            time.sleep(0.033)  # ~30 fps producer pace

    def _emit_incident(self, cfg: MonitorConfig, winner: ModuleResult) -> None:
        label = winner.detection_id.replace("_", " ")
        log_incident(
            label=label,
            confidence=winner.confidence,
            detection_id=winner.detection_id,
            camera_name=cfg.camera_name,
            video_path=f"incidents/{winner.detection_id}/clip.mp4",
        )
        payload = {
            "detection_id": winner.detection_id,
            "label": label,
            "confidence": winner.confidence,
            "camera_name": cfg.camera_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        logger.info("INCIDENT confirmed %s @ %.1f%%", label, winner.confidence * 100)
        if self._on_alert:
            self._on_alert(payload)


# ---------------------------------------------------------------------------
# Local smoke entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    def _on_segment(packet: bytes) -> None:
        kind = packet[0]
        logger.debug("segment kind=%s bytes=%s", kind, len(packet))

    pipe = MonitorPipeline(on_segment=_on_segment)
    pipe.start(MonitorConfig(camera_name="portfolio-demo"))
    try:
        time.sleep(3.0)
        print("snapshot:", pipe.snapshot())
    finally:
        pipe.stop()


if __name__ == "__main__":
    main()
