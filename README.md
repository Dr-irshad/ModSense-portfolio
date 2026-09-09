# ModSense — Edge Safety Vision Portfolio

**Real-time multi-module video intelligence for violence, weapons, fall, fire, and vaping detection.**

Built for high-throughput edge pipelines: threaded capture → multi-engine inference → geometry edge-validation → async fan-out streaming → durable incident archive.

> This repository is a **sanitized architecture showcase** derived from the private ModSense production codebase. Proprietary model weights, API keys, customer RTSP endpoints, and training artifacts are intentionally omitted.

---

## Architecture map (data routing)

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         INPUT LAYER                                      │
│   Upload MP4  │  Webcam  │  RTSP / CCTV  →  VideoSource adapter          │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │ frames (BGR ndarray)
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                    MONITOR WORKER THREAD                                 │
│                    (daemon: modsense-monitor)                            │
│                                                                          │
│   ┌─────────────┐    ┌──────────────────┐    ┌─────────────────────┐   │
│   │ Infer cadence│───▶│ DetectorRouter   │───▶│ Edge validators     │   │
│   │ every N frames│   │ (multi-engine)   │    │ (<10ms geometry)    │   │
│   └─────────────┘    └────────┬─────────┘    └──────────┬──────────┘   │
│                               │                         │                │
│                    ┌──────────▼──────────┐              │                │
│                    │ Staged risk gate    │◀─────────────┘                │
│                    │ (confirm N frames)  │                               │
│                    └──────────┬──────────┘                               │
│                               │                                          │
│          ┌────────────────────┼────────────────────┐                     │
│          ▼                    ▼                    ▼                     │
│   Preview JPEG          Incident clip         SQLite log                 │
│   (lock + gen)          + JSON sidecar        safety_logs.db             │
└──────────┬───────────────────────────────────────────────────────────────┘
           │ on_segment(bytes)  ── thread-safe bridge ──▶  call_soon_threadsafe
           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                 ASYNC STREAM SERVER (FastAPI + asyncio)                  │
│                                                                          │
│   /health        →  runtime KPIs + subscriber count                      │
│   /preview.jpg   →  latest JPEG snapshot                                 │
│   /mjpeg         →  multipart/x-mixed-replace (~50 fps cap)              │
│   /ws/live       →  fMP4 binary fan-out (asyncio.Queue maxsize=128)      │
│   /api/v1/incidents →  SQLite incident archive CRUD                      │
│                                                                          │
│   Drop-oldest on QueueFull  │  Segment replay cache (deque maxlen=96)    │
└──────────────────────────────────────────────────────────────────────────┘
```

### Module routing block

```
DetectorRouter.predict_frame(frame)
    ├─ violence engine ────────── fights / aggression
    ├─ weapons engine ─────────── firearm / edged (shared weight slot)
    ├─ vape engine ────────────── cigarette / vape ROI
    ├─ fall / pose engine ─────── collapse / medical distress
    ├─ fire engine ────────────── smoke / flame
    └─ zone tracker ───────────── intrusion / loitering (roadmap)
```

---

## Core performance indicators

| KPI | Target / design | Mechanism |
|-----|-----------------|-----------|
| **Edge validation latency** | **&lt; 10 ms / frame** | Pure geometry + confidence filters (no second model pass) |
| Alert confirmation | 2–5 consecutive frames | Temporal streak gate before clip write |
| Infer cadence | every 1–2 frames (adaptive) | Scales with ready-engine count |
| Live preview | MJPEG ≤ ~50 fps | Async generator + sleep cap |
| WebSocket fan-out | non-blocking | `asyncio.Queue` + drop-oldest under backpressure |
| Stream bridge | thread → event loop | `loop.call_soon_threadsafe` |
| Segment join latency | late clients catch up | Replay cache of last 96 fMP4 packets |

Edge validation is intentionally cheap: bounding-box aspect ratios, pairwise overlap gates, class allow-lists, and confidence floors run in-process after inference so the UI never waits on a second GPU round-trip.

---

## Portfolio source files

| File | What it showcases |
|------|-------------------|
| [`pipeline_core.py`](pipeline_core.py) | Daemon worker thread, infer cadence, staged confirmation, edge validation placeholder, incident persistence |
| [`server_vlan.py`](server_vlan.py) | FastAPI routes, asyncio fan-out, SQLite schema, thread↔async bridge |

Proprietary inference is replaced with:

```python
# [PROPRIETARY WORK] Your custom YOLOv8 model inference runs here locally
```

---

## Run the showcase (demo mode)

```bash
cd portfolio
pip install fastapi uvicorn aiosqlite pydantic
python server_vlan.py
# → http://127.0.0.1:8765/health
# → http://127.0.0.1:8765/docs
```

Optional: drive the worker with a mock camera loop:

```bash
python pipeline_core.py
```

---

## Design principles demonstrated

1. **UI never blocks on inference** — capture/infer/encode live on a dedicated daemon thread.
2. **Backpressure-aware streaming** — bounded queues drop oldest frames instead of stalling producers.
3. **Edge-first false-positive control** — geometry validators before alert promotion.
4. **Durable evidence** — SQLite + incident JSON sidecars with confidence banding.
5. **Clean async boundary** — producer threads publish; FastAPI event loop fans out to N clients.

---

## Privacy & sanitization

This portfolio **does not include**:

- Model weight binaries or training datasets  
- Roboflow / cloud API keys  
- Customer RTSP credentials or site YAML  
- Absolute host paths or cloud droplet IPs  
- Production incident videos  

---

## License / submission note

Prepared as a curated public architecture sample for hackathon and portfolio review.  
Full production system remains private under enterprise licensing.
