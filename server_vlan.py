"""
ModSense — PUBLIC ARCHITECTURE SAMPLE
File: server_vlan.py

Headless FastAPI matrix: health, fleet start/stop, incident CRUD, alert ring,
placeholder MJPEG, WebSocket fan-out with drop-oldest backpressure.

A live demo page is served at / so reviewers see alerts without opening /docs.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import logging
import os
import sqlite3
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from pipeline_core import (  # type: ignore[import-not-found]
    DB_PATH,
    MAX_PARALLEL_CHANNELS,
    PUBLIC_MODULES,
    MonitorConfig,
    MonitorPipeline,
    adaptive_stride,
    demo_mode_enabled,
    gate_boxes,
    init_db,
    invoke_resident_model_slot,
)

logger = logging.getLogger("modsense.public.server_vlan")

HOST = os.environ.get("MODSENSE_STREAM_HOST", "0.0.0.0")
PORT = int(os.environ.get("MODSENSE_STREAM_PORT", "8765"))
DB_FILE = Path(os.environ.get("MODSENSE_DB_PATH", str(DB_PATH)))
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
DEMO_HTML = HERE / "demo.html"

# 1×1 JPEG so /mjpeg is a valid multipart stream (preview is a placeholder).
_PLACEHOLDER_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRof"
    "Hh0aHBwgJCQgICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwh"
    "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/"
    "wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAn/xAAUEAEAAAAAAAAA"
    "AAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA"
    "/9oADAMBAAIQAxAAAAGcP//Z"
)


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in {"0", "false", "no", "off"}


# ===========================================================================
# Public API contracts
# ===========================================================================

class IncidentOut(BaseModel):
    id: int
    timestamp: str
    label: str
    confidence: float
    video_path: str | None = None
    module_id: str | None = None
    camera_name: str | None = None
    channel_id: int | None = None


class IncidentCreate(BaseModel):
    label: str = Field(..., min_length=1, max_length=128)
    confidence: float = Field(..., ge=0.0, le=1.0)
    module_id: str = "manual"
    camera_name: str = "api"
    channel_id: int = 0
    video_path: str | None = None


class FleetStartRequest(BaseModel):
    channel_count: int = Field(default=4, ge=1, le=MAX_PARALLEL_CHANNELS)
    site_code: str = Field(default="CAMPUS-DEMO-01", max_length=64)

    @field_validator("site_code")
    @classmethod
    def _reject_credential_like_labels(cls, value: str) -> str:
        banned = ("token", "password", "apikey", "secret", "bearer")
        low = value.lower()
        if any(b in low for b in banned):
            raise ValueError("site_code must not embed credential material")
        return value


class HealthOut(BaseModel):
    status: str
    monitor_running: bool
    demo_mode: bool
    frame_count: int
    channel_count: int
    max_channels: int
    subscribers: int
    segment_cache: int
    event_loop_ready: bool
    db_path: str
    data_plane: str = "on-premises"
    detector_status: str = "not-included-in-this-repo"


# ===========================================================================
# Async fan-out (thread → event loop)
# ===========================================================================

_subscribers: list[asyncio.Queue[bytes]] = []
_sub_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_segment_cache: collections.deque[bytes] = collections.deque(maxlen=96)
_last_init_packet: bytes | None = None
_pipeline: MonitorPipeline | None = None
_alert_ring: collections.deque[dict[str, Any]] = collections.deque(maxlen=64)


def _cache_segment(packet: bytes) -> None:
    global _last_init_packet
    if not packet:
        return
    if packet[0:1] == b"\x01":
        _last_init_packet = packet
        _segment_cache.clear()
    _segment_cache.append(packet)


def broadcast_segment(packet: bytes) -> None:
    _cache_segment(packet)
    loop = _loop
    if loop is None or not loop.is_running():
        return

    with _sub_lock:
        queues = list(_subscribers)

    def _enqueue(q: asyncio.Queue[bytes]) -> None:
        try:
            q.put_nowait(packet)
        except asyncio.QueueFull:
            try:
                q.get_nowait()
            except Exception:
                pass
            try:
                q.put_nowait(packet)
            except asyncio.QueueFull:
                pass

    for q in queues:
        try:
            loop.call_soon_threadsafe(_enqueue, q)
        except Exception as exc:  # noqa: BLE001
            logger.debug("broadcast skipped: %s", exc)


def _on_alert(payload: dict[str, Any]) -> None:
    _alert_ring.appendleft(payload)


def get_pipeline() -> MonitorPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = MonitorPipeline(on_segment=broadcast_segment, on_alert=_on_alert)
    return _pipeline


# ===========================================================================
# Database helpers
# ===========================================================================

def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def fetch_incidents(limit: int = 50) -> list[IncidentOut]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, label, confidence, video_path, "
            "module_id, camera_name, channel_id "
            "FROM incidents ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [IncidentOut(**dict(row)) for row in rows]


def insert_incident(body: IncidentCreate) -> IncidentOut:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO incidents "
            "(timestamp, label, confidence, video_path, module_id, camera_name, channel_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                ts,
                body.label,
                body.confidence,
                body.video_path,
                body.module_id,
                body.camera_name,
                body.channel_id,
            ),
        )
        conn.commit()
        row_id = int(cur.lastrowid)
    return IncidentOut(
        id=row_id,
        timestamp=ts,
        label=body.label,
        confidence=body.confidence,
        video_path=body.video_path,
        module_id=body.module_id,
        camera_name=body.camera_name,
        channel_id=body.channel_id,
    )


def conference_replay(*, lanes: int = 4, frames: int = 480) -> list[dict[str, Any]]:
    """Offline alert script for demo.html. No sleep and no detector weights.

    The stride and the 3-frame streak follow ``ChannelWorker``. Timestamps are
    the frame index, so two runs print the same script.
    """
    from pipeline_core import (  # type: ignore[import-not-found]
        CONFIRM_FRAMES,
        PUBLIC_MODULES,
        adaptive_stride,
        gate_boxes,
        init_db,
        invoke_resident_model_slot,
        log_incident,
        public_label,
    )

    init_db(DB_FILE)

    stride = adaptive_stride(active_channels=lanes)
    streaks = [0] * (lanes + 1)
    cooldowns = [0] * (lanes + 1)
    alerts: list[dict[str, Any]] = []
    for frame_idx in range(1, frames + 1):
        for channel_id in range(1, lanes + 1):
            if cooldowns[channel_id] > 0:
                cooldowns[channel_id] -= 1
        if frame_idx % stride != 0:
            continue
        for channel_id in range(1, lanes + 1):
            results = invoke_resident_model_slot(
                None,
                PUBLIC_MODULES,
                channel_id=channel_id,
                frame_idx=frame_idx,
            )
            for result in results:
                result.boxes = gate_boxes(result.boxes)
                if result.boxes:
                    result.confidence = max(box.confidence for box in result.boxes)
                    result.triggered = result.confidence >= 0.50
            triggered = [result for result in results if result.triggered]
            streaks[channel_id] = streaks[channel_id] + 1 if triggered else 0
            if streaks[channel_id] >= CONFIRM_FRAMES and triggered and cooldowns[channel_id] == 0:
                winner = max(triggered, key=lambda result: result.confidence)
                stamp = f"t={frame_idx:04d}"
                payload = {
                    "channel_id": channel_id,
                    "camera_name": f"cam-{channel_id:02d}",
                    "module_id": winner.module_id,
                    "label": public_label(winner.module_id),
                    "confidence": round(float(winner.confidence), 3),
                    "note": "conference-replay",
                    "timestamp": stamp,
                }
                log_incident(
                    label=payload["label"],
                    confidence=float(payload["confidence"]),
                    module_id=winner.module_id,
                    camera_name=payload["camera_name"],
                    channel_id=channel_id,
                    db_path=DB_FILE,
                    timestamp=stamp,
                )
                alerts.append(payload)
                streaks[channel_id] = 0
                cooldowns[channel_id] = 90
    return alerts


def _load_conference_replay() -> None:
    if not _env_flag("MODSENSE_CONFERENCE_DEMO", "0"):
        return
    for payload in conference_replay():
        _alert_ring.appendleft(payload)
    logger.info("conference replay alerts=%s", len(_alert_ring))


def _autostart_fleet() -> None:
    if not _env_flag("MODSENSE_AUTOSTART", "1"):
        return
    try:
        n = int(os.environ.get("MODSENSE_AUTOSTART_CHANNELS", "4"))
    except ValueError:
        n = 4
    n = max(1, min(n, MAX_PARALLEL_CHANNELS))
    pipe = get_pipeline()
    pipe.start(MonitorConfig.mock_vlan_grid(n))
    logger.info("autostart fleet channels=%s", n)


# ===========================================================================
# FastAPI application
# ===========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _loop
    _loop = asyncio.get_running_loop()
    init_db(DB_FILE)
    _load_conference_replay()
    _autostart_fleet()
    logger.info("public VLAN API ready host=%s port=%s", HOST, PORT)
    yield
    if _pipeline is not None:
        _pipeline.stop()


app = FastAPI(
    title="ModSense On-Prem Safety API",
    version="1.1.0-hackathon",
    description=(
        "Public orchestration sample for ModSense. "
        "Resident detector weights are not included; demo mode emits synthetic alerts."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if ASSETS.is_dir():
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")


@app.get("/", response_class=HTMLResponse)
async def root() -> HTMLResponse:
    if DEMO_HTML.is_file():
        return HTMLResponse(DEMO_HTML.read_text(encoding="utf-8"))
    return HTMLResponse(
        "<p>ModSense API. Open <a href='/docs'>/docs</a> or "
        "<a href='/health'>/health</a>.</p>"
    )


@app.get("/api")
async def api_index() -> JSONResponse:
    return JSONResponse(
        {
            "service": "ModSense On-Prem Safety API",
            "demo": "/",
            "docs": "/docs",
            "health": "/health",
            "incidents": "/api/v1/incidents",
            "alerts": "/api/v1/alerts/recent",
            "ws": "/ws/live",
            "max_channels": MAX_PARALLEL_CHANNELS,
            "demo_mode": demo_mode_enabled(),
        }
    )


@app.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    snap = get_pipeline().snapshot()
    return HealthOut(
        status="ok",
        monitor_running=bool(snap["running"]),
        demo_mode=bool(snap.get("demo_mode")),
        frame_count=int(snap["frame_count"]),
        channel_count=int(snap["channel_count"]),
        max_channels=int(snap["max_channels"]),
        subscribers=len(_subscribers),
        segment_cache=len(_segment_cache),
        event_loop_ready=bool(_loop and _loop.is_running()),
        db_path=str(DB_FILE),
    )


@app.post("/api/v1/monitor/start")
async def monitor_start(body: FleetStartRequest | None = None) -> dict[str, Any]:
    req = body or FleetStartRequest()
    cfg = MonitorConfig.mock_vlan_grid(req.channel_count)
    cfg.site_code = req.site_code
    pipe = get_pipeline()
    pipe.start(cfg)
    return {
        "ok": True,
        "note": "Mock VLAN fleet. Demo alerts are synthetic; weights are not in this repo.",
        "snapshot": pipe.snapshot(),
    }


@app.post("/api/v1/monitor/stop")
async def monitor_stop() -> dict[str, Any]:
    pipe = get_pipeline()
    pipe.stop()
    return {"ok": True, "snapshot": pipe.snapshot()}


@app.get("/api/v1/monitor/snapshot")
async def monitor_snapshot() -> dict[str, Any]:
    return get_pipeline().snapshot()


@app.get("/api/v1/alerts/recent")
async def recent_alerts() -> list[dict[str, Any]]:
    return list(_alert_ring)


@app.get("/api/v1/incidents", response_model=list[IncidentOut])
async def list_incidents(limit: int = 50) -> list[IncidentOut]:
    return fetch_incidents(max(1, min(limit, 500)))


@app.post("/api/v1/incidents", response_model=IncidentOut, status_code=201)
async def create_incident(body: IncidentCreate) -> IncidentOut:
    return insert_incident(body)


@app.get("/api/v1/incidents/{incident_id}", response_model=IncidentOut)
async def get_incident(incident_id: int) -> IncidentOut:
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, timestamp, label, confidence, video_path, "
            "module_id, camera_name, channel_id "
            "FROM incidents WHERE id = ?",
            (incident_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Incident not found")
        return IncidentOut(**dict(row))


@app.delete("/api/v1/incidents/{incident_id}")
async def delete_incident(incident_id: int) -> dict[str, Any]:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM incidents WHERE id = ?", (incident_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Incident not found")
        return {"ok": True, "deleted": incident_id}


@app.get("/mjpeg")
async def mjpeg_stream() -> StreamingResponse:
    async def _frames() -> AsyncIterator[bytes]:
        boundary = b"frame"
        while True:
            header = (
                b"--" + boundary + b"\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(_PLACEHOLDER_JPEG)).encode("ascii") + b"\r\n\r\n"
            )
            yield header + _PLACEHOLDER_JPEG + b"\r\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(
        _frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
        },
    )


@app.get("/demo.mp4")
async def demo_mp4() -> FileResponse:
    path = ASSETS / "demo.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="assets/demo.mp4 not found")
    return FileResponse(path, media_type="video/mp4")


@app.websocket("/ws/live")
async def live_ws(ws: WebSocket) -> None:
    await ws.accept()
    await ws.send_json(
        {
            "type": "ready",
            "plane": "on-premises",
            "max_channels": MAX_PARALLEL_CHANNELS,
            "demo_mode": demo_mode_enabled(),
        }
    )

    queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=128)
    with _sub_lock:
        _subscribers.append(queue)

    for cached in list(_segment_cache):
        try:
            await ws.send_bytes(cached)
        except (WebSocketDisconnect, RuntimeError):
            break
    if not _segment_cache and _last_init_packet:
        await ws.send_bytes(_last_init_packet)

    try:
        while True:
            try:
                packet = await asyncio.wait_for(queue.get(), timeout=30.0)
                await ws.send_bytes(packet)
            except asyncio.TimeoutError:
                await ws.send_json({"type": "ping"})
    except WebSocketDisconnect:
        logger.info("client disconnected")
    finally:
        with _sub_lock:
            if queue in _subscribers:
                _subscribers.remove(queue)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _process_snapshot() -> tuple[float, float]:
    """Return ``(cpu_seconds, rss_bytes)`` for this process.

    Windows uses ``GetProcessTimes`` and ``GetProcessMemoryInfo``. Other
    platforms use :mod:`resource` when it is present. A missing reading is 0.
    """
    import sys

    cpu_seconds = 0.0
    rss_bytes = 0.0
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class FILETIME(ctypes.Structure):
            _fields_ = [
                ("dwLowDateTime", wintypes.DWORD),
                ("dwHighDateTime", wintypes.DWORD),
            ]

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        def _filetime_seconds(value: FILETIME) -> float:
            ticks = (int(value.dwHighDateTime) << 32) | int(value.dwLowDateTime)
            return ticks * 1e-7

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetProcessTimes.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(FILETIME),
            ctypes.POINTER(FILETIME),
            ctypes.POINTER(FILETIME),
            ctypes.POINTER(FILETIME),
        ]
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        process = kernel32.GetCurrentProcess()
        creation, exit_time, kernel, user = FILETIME(), FILETIME(), FILETIME(), FILETIME()
        if kernel32.GetProcessTimes(
            process,
            ctypes.byref(creation),
            ctypes.byref(exit_time),
            ctypes.byref(kernel),
            ctypes.byref(user),
        ):
            cpu_seconds = _filetime_seconds(kernel) + _filetime_seconds(user)
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            rss_bytes = float(counters.WorkingSetSize)
        return cpu_seconds, rss_bytes

    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        cpu_seconds = float(usage.ru_utime + usage.ru_stime)
        rss_bytes = float(usage.ru_maxrss)
        if sys.platform != "darwin":
            rss_bytes *= 1024.0
    except Exception:
        return 0.0, 0.0
    return cpu_seconds, rss_bytes


def _run_policy(
    lanes: int,
    stride: int,
    frames_per_lane: int,
) -> dict[str, float | int | str]:
    """Time one scheduling policy. Weights are not loaded."""
    import time

    latencies_ms: list[float] = []
    invocations = 0
    cpu_before, _rss_before = _process_snapshot()
    started = time.perf_counter()
    for frame_idx in range(1, frames_per_lane + 1):
        tick = time.perf_counter()
        if frame_idx % stride == 0:
            for channel_id in range(1, lanes + 1):
                results = invoke_resident_model_slot(
                    None,
                    PUBLIC_MODULES,
                    channel_id=channel_id,
                    frame_idx=frame_idx,
                )
                invocations += 1
                for result in results:
                    result.boxes = gate_boxes(result.boxes)
        latencies_ms.append((time.perf_counter() - tick) * 1000.0)
    elapsed = max(time.perf_counter() - started, 1e-9)
    cpu_after, rss_after = _process_snapshot()
    total_frames = lanes * frames_per_lane
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    return {
        "lanes": lanes,
        "stride": stride,
        "frames": total_frames,
        "slot_invocations": invocations,
        "elapsed_s": round(elapsed, 6),
        "fps": round(total_frames / elapsed, 2),
        "mean_ms": round(mean_ms, 4),
        "p95_ms": round(_percentile(latencies_ms, 0.95), 4),
        "p99_ms": round(_percentile(latencies_ms, 0.99), 4),
        "cpu_seconds": round(max(0.0, cpu_after - cpu_before), 4),
        "rss_mib": round(rss_after / (1024.0 * 1024.0), 2),
    }


def benchmark_lanes(
    lane_counts: tuple[int, ...] = (1, 4, 8, 16, 24),
    frames_per_lane: int = 400,
) -> list[dict[str, float | int | str]]:
    """Profile uniform stride 1 against ``adaptive_stride`` at each lane count.

    Latency samples are per fleet tick, in milliseconds. FPS divides every
    simulated frame, including ticks the stride skips, by wall time.
    Resident weights are not loaded, so this is not a detector measurement.
    """
    rows: list[dict[str, float | int | str]] = []
    for lanes in lane_counts:
        uniform = _run_policy(lanes, 1, frames_per_lane)
        uniform["policy"] = "uniform"
        adaptive = _run_policy(lanes, adaptive_stride(active_channels=lanes), frames_per_lane)
        adaptive["policy"] = "adaptive"
        rows.extend((uniform, adaptive))
    return rows


def _latex_table(rows: list[dict[str, float | int | str]]) -> str:
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Policy & Lanes & Stride & FPS & Mean ms & p95 ms & p99 ms & RSS MiB \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['policy']} & {row['lanes']} & {row['stride']} & {row['fps']} & "
            f"{row['mean_ms']} & {row['p95_ms']} & {row['p99_ms']} & {row['rss_mib']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def format_benchmark(rows: list[dict[str, float | int | str]]) -> str:
    """JSON, Markdown, and a LaTeX tabular for the journal experiments section."""
    import json

    header = "| Policy | Lanes | Stride | FPS | Mean ms | p95 ms | p99 ms | CPU s | RSS MiB |"
    rule = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    body = [
        "| {policy} | {lanes} | {stride} | {fps} | {mean_ms} | {p95_ms} | {p99_ms} | {cpu_seconds} | {rss_mib} |".format(
            **row
        )
        for row in rows
    ]
    markdown = "\n".join([header, rule, *body])
    latex = _latex_table(rows)
    payload = {
        "weights": "not-loaded",
        "note": (
            "Orchestration sample only. Uniform uses stride 1. "
            "Adaptive uses adaptive_stride. FPS is not a detector measurement."
        ),
        "rows": rows,
        "markdown": markdown,
        "latex": latex,
    }
    return json.dumps(payload, indent=2) + "\n\n" + markdown + "\n\n" + latex + "\n"


def main(argv: list[str] | None = None) -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="ModSense public edge API.")
    parser.add_argument(
        "--conference-demo",
        action="store_true",
        help="Serve demo.html with a deterministic 4-lane synthetic replay.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Profile FPS, mean/p95/p99 ms, and CPU/RAM at 1, 4, 8, 16, and 24 lanes.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.benchmark:
        print(format_benchmark(benchmark_lanes()), end="")
        return 0
    if args.conference_demo:
        os.environ["MODSENSE_DEMO"] = "1"
        os.environ["MODSENSE_AUTOSTART"] = "0"
        os.environ["MODSENSE_CONFERENCE_DEMO"] = "1"
        print(
            "Conference demo: deterministic synthetic replay. "
            f"Open http://127.0.0.1:{PORT}  Weights are not loaded.",
            flush=True,
        )
    uvicorn.run("server_vlan:app", host=HOST, port=PORT, reload=False, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
