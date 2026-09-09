"""
ModSense — server_vlan.py (sanitized portfolio showcase)

FastAPI live-stream + incident archive API.
Derived from the private stream_server + SQLite incident schema, with
proprietary NVENC paths and host credentials removed.

Highlights:
  • Thread → asyncio bridge via call_soon_threadsafe
  • Per-client asyncio.Queue fan-out with drop-oldest backpressure
  • Segment replay cache for late WebSocket joiners
  • Clean SQLite schema + REST endpoints for the incident archive
"""

from __future__ import annotations

import asyncio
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
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

# Portfolio-local worker (sanitized). In production this imports MonitorPipeline
# from the private streaming package and wires NVENC segment callbacks.
from pipeline_core import (  # type: ignore[import-not-found]
    DB_PATH,
    MonitorConfig,
    MonitorPipeline,
    init_db,
)

logger = logging.getLogger("modsense.server_vlan")

HOST = os.environ.get("MODSENSE_STREAM_HOST", "0.0.0.0")
PORT = int(os.environ.get("MODSENSE_STREAM_PORT", "8765"))
DB_FILE = Path(os.environ.get("MODSENSE_DB_PATH", str(DB_PATH)))


# ---------------------------------------------------------------------------
# Pydantic API models (clean public contract)
# ---------------------------------------------------------------------------

class IncidentOut(BaseModel):
    id: int
    timestamp: str
    label: str
    confidence: float
    video_path: str | None = None
    detection_id: str | None = None
    camera_name: str | None = None


class IncidentCreate(BaseModel):
    label: str = Field(..., min_length=1, max_length=128)
    confidence: float = Field(..., ge=0.0, le=1.0)
    detection_id: str = "manual"
    camera_name: str = "api"
    video_path: str | None = None


class HealthOut(BaseModel):
    status: str
    monitor_running: bool
    frame_count: int
    subscribers: int
    segment_cache: int
    event_loop_ready: bool
    edge_validation_budget_ms: float = 10.0
    db_path: str


# ---------------------------------------------------------------------------
# Async fan-out state (mirrors production stream_server)
# ---------------------------------------------------------------------------

_subscribers: list[asyncio.Queue[bytes]] = []
_sub_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_segment_cache: collections.deque[bytes] = collections.deque(maxlen=96)
_last_init_packet: bytes | None = None
_pipeline: MonitorPipeline | None = None


def _cache_segment(packet: bytes) -> None:
    global _last_init_packet
    if not packet:
        return
    if packet[0:1] == b"\x01":
        _last_init_packet = packet
        _segment_cache.clear()
    _segment_cache.append(packet)


def broadcast_segment(packet: bytes) -> None:
    """Producer-thread entry: enqueue for every live WebSocket client."""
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
            # Drop-oldest under backpressure — prefer freshness over backlog.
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
            logger.debug("segment broadcast failed: %s", exc)


def get_pipeline() -> MonitorPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = MonitorPipeline(on_segment=broadcast_segment)
    return _pipeline


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def fetch_incidents(limit: int = 50) -> list[IncidentOut]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, label, confidence, video_path, detection_id, camera_name "
            "FROM incidents ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [IncidentOut(**dict(row)) for row in rows]


def insert_incident(body: IncidentCreate) -> IncidentOut:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO incidents "
            "(timestamp, label, confidence, video_path, detection_id, camera_name) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                ts,
                body.label,
                body.confidence,
                body.video_path,
                body.detection_id,
                body.camera_name,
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
        detection_id=body.detection_id,
        camera_name=body.camera_name,
    )


# ---------------------------------------------------------------------------
# FastAPI app lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _loop
    _loop = asyncio.get_running_loop()
    init_db(DB_FILE)
    logger.info("ModSense VLAN stream API ready on %s:%s", HOST, PORT)
    yield
    pipe = _pipeline
    if pipe is not None:
        pipe.stop()


app = FastAPI(
    title="ModSense Live Stream & Incident API",
    version="1.0.0-portfolio",
    description=(
        "Sanitized FastAPI surface for the ModSense high-throughput edge pipeline. "
        "Demonstrates thread→asyncio bridging, MJPEG/WebSocket fan-out, and SQLite archive."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health + control
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    pipe = get_pipeline()
    snap = pipe.snapshot()
    return HealthOut(
        status="ok",
        monitor_running=bool(snap["running"]),
        frame_count=int(snap["frame_count"]),
        subscribers=len(_subscribers),
        segment_cache=len(_segment_cache),
        event_loop_ready=bool(_loop and _loop.is_running()),
        db_path=str(DB_FILE),
    )


@app.post("/api/v1/monitor/start")
async def monitor_start(camera_name: str = "cam-01") -> dict[str, Any]:
    pipe = get_pipeline()
    pipe.start(MonitorConfig(camera_name=camera_name))
    return {"ok": True, "camera_name": camera_name, "snapshot": pipe.snapshot()}


@app.post("/api/v1/monitor/stop")
async def monitor_stop() -> dict[str, Any]:
    pipe = get_pipeline()
    pipe.stop()
    return {"ok": True, "snapshot": pipe.snapshot()}


# ---------------------------------------------------------------------------
# Incident archive (database schema ↔ REST)
# ---------------------------------------------------------------------------

@app.get("/api/v1/incidents", response_model=list[IncidentOut])
async def list_incidents(limit: int = 50) -> list[IncidentOut]:
    limit = max(1, min(limit, 500))
    return fetch_incidents(limit)


@app.post("/api/v1/incidents", response_model=IncidentOut, status_code=201)
async def create_incident(body: IncidentCreate) -> IncidentOut:
    return insert_incident(body)


@app.get("/api/v1/incidents/{incident_id}", response_model=IncidentOut)
async def get_incident(incident_id: int) -> IncidentOut:
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, timestamp, label, confidence, video_path, detection_id, camera_name "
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


# ---------------------------------------------------------------------------
# Live preview streams
# ---------------------------------------------------------------------------

@app.get("/mjpeg")
async def mjpeg_stream() -> StreamingResponse:
    """Multipart JPEG placeholder stream (production serves live preview buffer)."""

    async def _frames() -> AsyncIterator[bytes]:
        boundary = b"frame"
        tick = 0
        while True:
            tick += 1
            # Portfolio: synthetic keepalive body. Production yields real JPEG bytes
            # from a generation-guarded preview_buffer updated by the worker thread.
            body = f"frame-{tick}".encode()
            header = (
                b"--" + boundary + b"\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n"
            )
            yield header + body + b"\r\n"
            await asyncio.sleep(0.02)  # ~50 fps cap

    return StreamingResponse(
        _frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
        },
    )


@app.websocket("/ws/live")
async def live_ws(ws: WebSocket) -> None:
    """Binary fMP4 fan-out channel with replay cache + keepalive ping."""
    await ws.accept()
    await ws.send_json(
        {
            "type": "ready",
            "mimeCodec": 'video/mp4; codecs="avc1.42E01E"',
            "note": "portfolio placeholder — production streams NVENC fMP4",
        }
    )

    queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=128)
    with _sub_lock:
        _subscribers.append(queue)

    # Late joiners receive recent segments first.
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
        logger.info("stream client disconnected")
    finally:
        with _sub_lock:
            if queue in _subscribers:
                _subscribers.remove(queue)


@app.get("/")
async def root() -> JSONResponse:
    return JSONResponse(
        {
            "service": "ModSense VLAN Stream API",
            "docs": "/docs",
            "health": "/health",
            "incidents": "/api/v1/incidents",
            "ws": "/ws/live",
        }
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run(
        "server_vlan:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
