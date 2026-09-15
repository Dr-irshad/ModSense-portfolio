# ModSense

**Turns existing CCTV into on-prem safety alerts — fight, knife, vape, fall, and fire — in about 1–2 seconds. Video stays on the campus network.**

<p align="center">
  <img src="assets/logo.png" alt="ModSense — AI Security Platform" width="280" />
</p>

<p align="center">
  <video src="assets/demo.mp4" width="80%" controls playsinline muted loop>
    <a href="assets/demo.mp4">Download the ModSense demo</a>
  </video>
</p>

<p align="center">
  <a href="assets/demo.mp4"><strong>▶ Watch the annotated demo</strong></a>
  ·
  <a href="https://modgenix.com">modgenix.com</a>
  ·
  <a href="mailto:info@modgenix.com">info@modgenix.com</a>
</p>

```text
CCTV (RTSP) → on-prem edge box → detect → confirm 3 frames → clip + JSON alert
                                              ↓
                         local dashboard / phone / security desk
```

This public repo is the **architecture sample** judges can clone. Licensed YOLO weights are not included. A built-in **demo mode** still emits live alerts so you can see the plumbing work.

---

## Problem

Most campuses already have cameras. Review is still after the fact. Staff cannot watch 24 feeds at once, and sending video to the cloud is a privacy non-starter under Hong Kong PDPO.

## What ModSense does

Run an edge box on the same VLAN as the cameras. When a licensed module fires and holds for **3 consecutive frames**, the box writes a local clip + SQLite row and pushes a JSON alert. No cloud required.

| Module | What it looks for | Status in product |
| :--- | :--- | :--- |
| `fights_aggression` | Physical fight / aggression | Live |
| `edged_weapons` | Visible knife / blade | Live |
| `vaping_smoking` | Indoor vape / smoke | Live |
| `falls_medical` | Collapse / medical distress | Live |
| `fire_smoke` | Fire / smoke | In progress / demo slot |

Customers license only the modules they need. The same dashboard adapts per site.

---

## Two-minute walkthrough

```bash
pip install -r requirements.txt
python server_vlan.py
```

Then open:

- [http://127.0.0.1:8765](http://127.0.0.1:8765) — live demo board (alerts + evidence log)
- [http://127.0.0.1:8765/docs](http://127.0.0.1:8765/docs) — FastAPI
- [http://127.0.0.1:8765/health](http://127.0.0.1:8765/health) — fleet snapshot

Four mock cameras start automatically. Within a few seconds you should see **Fight / Knife / Vape / Fall / Fire** events appear on the board and in `safety_logs.db`.

```bash
# optional
POST /api/v1/monitor/start   {"channel_count": 8, "site_code": "CAMPUS-DEMO-01"}
GET  /api/v1/alerts/recent
GET  /api/v1/incidents
```

Set `MODSENSE_DEMO=0` to silence synthetic detections (pure stub). Set `MODSENSE_AUTOSTART=0` if you want a quiet process until you hit Start.

---

## Architecture

```mermaid
flowchart LR
  cams[Campus CCTV<br/>up to 24 RTSP] --> edge[On-prem edge box]
  edge --> fleet[MonitorPipeline<br/>adaptive stride]
  edge --> api[FastAPI + WebSocket]
  fleet --> stub[Detector slot<br/>weights not in repo]
  stub --> confirm[Confirm 3 frames]
  confirm --> db[(Local SQLite)]
  confirm --> api
  api --> desk[Dashboard / phone / desk]
```

| Piece | File | Role |
| :--- | :--- | :--- |
| Camera fleet | `pipeline_core.py` | Up to 24 daemon lanes, stride, confirm window, SQLite |
| HTTP / WS | `server_vlan.py` | Health, start/stop, incidents, alert ring, demo page |
| Demo UI | `demo.html` | Judge-facing live board |

Production injects the licensed engines into `invoke_resident_model_slot()`. This repo never loads `.pt` / `.onnx` files.

---

## Numbers we will stand behind

| Metric | Value |
| :--- | :--- |
| Alert confirmation | 3 consecutive positive frames |
| Camera lanes on one box | Up to 24 RTSP channels |
| Typical alert time (product) | About 1–2 seconds after the event is visible |
| Data plane | On-prem SQLite + private VLAN — cloud optional, not required |

We do **not** claim sub-10 ms multi-class YOLO on 24 streams. The public mock ticks at ~30 Hz so the confirm window is easy to watch.

---

## Privacy

- Inference is designed to run on-prem (campus / factory / hospital VLAN).
- Evidence is a local SQLite file (`safety_logs.db`) plus clip sidecars.
- This sample uses fake RTSP URLs (`rtsp://192.168.1.X/stream`) and site code `CAMPUS-DEMO-01`.

---

## What is not in this repository

| Kept private | What you get here |
| :--- | :--- |
| Neural weights and detector source | Thread / queue / VLAN orchestration |
| Real school names and admin tokens | Generic `CAMPUS-DEMO-01`, `cam-01`… |
| Production RTSP / API keys | Mock URLs and local SQLite |
| Private git history | Fresh public tree |

---

## Contact

**Modgenix AI Limited** · [info@modgenix.com](mailto:info@modgenix.com) · [modgenix.com](https://modgenix.com)
