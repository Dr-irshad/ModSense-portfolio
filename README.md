# ModSense

**Behaviour and safety events from ordinary video. The cameras stay on the local network.**

Fall and collapse is the worked measurement. A pose estimate supplies the hip midpoint and the shoulder line. A fall is a remembered descent, then a still posture on the floor, then continued stillness for prolonged lying. Fight, weapon, vape, and fire modules share that same camera path. They are not the only thing the system does.

This public repository contains that fall decision and the on-prem alert path. Licensed weights are not included. Demo mode emits synthetic alerts so the confirm, log, and dashboard can be watched without a camera.

<p align="center">
  <img src="assets/logo.png" alt="ModSense" width="280" />
</p>

<p align="center">
  <video src="assets/demo.mp4" width="80%" controls playsinline muted loop>
    <a href="assets/demo.mp4">Download the ModSense demo</a>
  </video>
</p>

<p align="center">
  <a href="assets/demo.mp4"><strong>Watch the annotated demo</strong></a>
  ·
  <a href="https://modgenix.com">modgenix.com</a>
  ·
  <a href="mailto:info@modgenix.com">info@modgenix.com</a>
</p>

```text
video → pose (hip, shoulders) → fall rule → confirm 3 frames → local clip + JSON
                                              ↓
                         local dashboard / phone / desk
```

---

## How a fall is decided

`fall_rule.py` is the audited decision. It does not load a network. Image y grows downward and is divided by the frame height. Joints 11 and 12 are the hip midpoint. Joints 5 and 6 are the shoulder line.

| Test | Rule |
| :--- | :--- |
| Descent | Hip vertical velocity at least 0.90 and shoulder velocity at least 0.45, remembered for 2.0 s |
| Fall | Hip at or below 0.72, shoulders at or below 0.60, both speeds at or below 0.08, and the remembered descent |
| Prolonged lying | That still floor posture continues for 60 s |
| Clear | Hip and shoulders leave the floor region |

```bash
python fall_rule.py
```

The printed trace is a schematic, not a recorded person. An appearance model can also score fall against normal. The kinematic rule is the one a later behaviour code can check, because it names the joints, the velocities, and the time window.

---

## What else shares the camera path

| Module | What it looks for | In this repository |
| :--- | :--- | :--- |
| `falls_medical` | Collapse, then prolonged lying | Decision rule in `fall_rule.py` |
| `fights_aggression` | Physical fight / aggression | Alert path only |
| `edged_weapons` | Visible knife / blade | Alert path only |
| `vaping_smoking` | Indoor vape / smoke | Alert path only |
| `fire_smoke` | Fire / smoke | Alert path only |

A site turns on the modules it needs. The dashboard is the same.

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

Four mock cameras start automatically. The first events are falls, then the other modules, on the board and in `safety_logs.db`. Those board events are synthetic. The fall numbers above are the decision; the board only shows that a confirmed alert is stored locally.

```bash
POST /api/v1/monitor/start   {"channel_count": 8, "site_code": "CAMPUS-DEMO-01"}
GET  /api/v1/alerts/recent
GET  /api/v1/incidents
```

Set `MODSENSE_DEMO=0` to silence synthetic detections. Set `MODSENSE_AUTOSTART=0` to wait until Start is pressed.

---

## Architecture

```mermaid
flowchart LR
  cams[Ordinary video<br/>up to 24 streams] --> edge[On-prem edge box]
  edge --> fleet[MonitorPipeline<br/>adaptive stride]
  edge --> api[FastAPI + WebSocket]
  fleet --> rule[Fall rule<br/>fall_rule.py]
  fleet --> stub[Other modules<br/>weights not in repo]
  rule --> confirm[Confirm 3 frames]
  stub --> confirm
  confirm --> db[(Local SQLite)]
  confirm --> api
  api --> desk[Dashboard / phone / desk]
```

| Piece | File | Role |
| :--- | :--- | :--- |
| Fall decision | `fall_rule.py` | Hip and shoulder velocities, floor test, prolonged lying |
| Camera fleet | `pipeline_core.py` | Up to 24 lanes, stride, confirm window, SQLite |
| HTTP / WS | `server_vlan.py` | Health, start/stop, incidents, alert ring, demo page |
| Demo UI | `demo.html` | Live board |

Production runs the pose model in front of `fall_rule.py` and injects the other engines at `invoke_resident_model_slot()`. This repository does not load `.pt` or `.onnx` files.

---

## Numbers this sample stands behind

| Metric | Value |
| :--- | :--- |
| Fall descent | Hip velocity ≥ 0.90, shoulder velocity ≥ 0.45, remembered 2.0 s |
| Fall posture | Hip ≥ 0.72, shoulders ≥ 0.60, speeds ≤ 0.08 |
| Prolonged lying | 60 s of that still posture |
| Alert confirmation | 3 consecutive positive frames on the camera path |
| Camera lanes on one box | Up to 24 streams |
| Data plane | On-prem SQLite. Cloud is optional. |

The public mock ticks at about 30 Hz so the confirm window is easy to watch. That tick is not a claim about model latency.

---

## Privacy

- Inference is designed to run on the same network as the cameras.
- Evidence is a local SQLite file (`safety_logs.db`) plus clip sidecars.
- This sample uses fake stream URLs (`rtsp://192.168.1.X/stream`) and site code `CAMPUS-DEMO-01`.

---

## What is not in this repository

| Kept private | What you get here |
| :--- | :--- |
| Neural weights and the other detector implementations | The fall decision and the alert path |
| Real site names and admin tokens | Generic `CAMPUS-DEMO-01`, `cam-01`… |
| Production stream URLs and API keys | Mock URLs and local SQLite |

---

## Contact

**Modgenix AI Limited** · [info@modgenix.com](mailto:info@modgenix.com) · [modgenix.com](https://modgenix.com)
