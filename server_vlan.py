"""
================================================================================
Project ModSense — PUBLIC CONCEPT SPEC (Sanitized)
File: server_vlan.py
Status: SAFETY-AUDITED — FastAPI / VLAN plumbing only
================================================================================

Attestation:
  • No proprietary inference, weight loaders, or vendor SDK calls
  • No institutional school names or production IP inventories
  • No administrative security tokens or private API access keys
  • Local SQLite only (safety_logs.db) — cloud-immune evidence plane
================================================================================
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
from pydantic import BaseModel, Field, field_validator

from pipeline_core import (  # type: ignore[import-not-found]
    DB_PATH,
    MAX_PARALLEL_CHANNELS,
    MonitorConfig,
    MonitorPipeline,
    init_db,
)

logger = logging.getLogger("modsense.public.server_vlan")

HOST = os.environ.get("MODSENSE_STREAM_HOST", "0.0.0.0")
PORT = int(os.environ.get("MODSENSE_STREAM_PORT", "8765"))
DB_FILE = Path(os.environ.get("MODSENSE_DB_PATH", str(DB_PATH)))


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
    frame_count: int
    channel_count: int
    max_channels: int
    subscribers: int
    segment_cache: int
    event_loop_ready: bool
    db_path: str
    data_plane: str = "on-premises-vlan-only"
    model_plane: str = "encrypted-resident-layer-not-in-repo"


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


# ===========================================================================
# FastAPI application
# ===========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _loop
    _loop = asyncio.get_running_loop()
    init_db(DB_FILE)
    logger.info("public VLAN API ready host=%s port=%s", HOST, PORT)
    yield
    if _pipeline is not None:
        _pipeline.stop()


app = FastAPI(
    title="ModSense Public VLAN Stream Matrix",
    version="1.0.1-public-spec-audited",
    description=(
        "Safety-audited FastAPI orchestration matrix. "
        "Proprietary model execution is excluded from this repository."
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


@app.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    snap = get_pipeline().snapshot()
    return HealthOut(
        status="ok",
        monitor_running=bool(snap["running"]),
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
        "note": "Mock VLAN fleet only — resident model layer not executed in public spec",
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
        tick = 0
        while True:
            tick += 1
            body = f"frame-{tick}".encode()
            header = (
                b"--" + boundary + b"\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n"
            )
            yield header + body + b"\r\n"
            await asyncio.sleep(0.02)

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
    await ws.accept()
    await ws.send_json(
        {
            "type": "ready",
            "plane": "on-premises-vlan",
            "max_channels": MAX_PARALLEL_CHANNELS,
            "model_plane": "encrypted-resident-layer-not-in-repo",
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


@app.get("/")
async def root() -> JSONResponse:
    return JSONResponse(
        {
            "service": "ModSense Public VLAN Matrix",
            "compliance": "safety-audited-public-concept-spec",
            "docs": "/docs",
            "health": "/health",
            "incidents": "/api/v1/incidents",
            "ws": "/ws/live",
            "max_channels": MAX_PARALLEL_CHANNELS,
        }
    )


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run("server_vlan:app", host=HOST, port=PORT, reload=False, log_level="info")


if __name__ == "__main__":
    main()
