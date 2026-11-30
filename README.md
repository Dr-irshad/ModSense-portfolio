# ModSense

**One camera path, many detectors. Video stays on the local network.**

ModSense is not a fall-only system. The demo video shows the same platform raising alerts for violence and physical incidents, firearms, vape and cigarettes, knives, falls, intruders, abandoned objects, and theft. Fire, abuse patterns, slip-trip, and loitering are on the same licensed list. A site turns on the modules it needs. The dashboard is the same.

This public repository is that multi-detection path. Licensed weights are not included. Demo mode emits synthetic alerts for every module so the confirm, log, and dashboard can be watched without a camera.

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
video → licensed detectors → confirm 3 frames → local clip + JSON
                                              ↓
                         local dashboard / phone / desk
```

---

## Detectors

These are the modules in the demo video and on the license list. None of them is the whole product.

| Module | What it looks for | Shown in the demo video |
| :--- | :--- | :--- |
| `fights_aggression` | Violence, pushing, physical incident | Yes |
| `firearms` | Visible firearm | Yes |
| `vaping_smoking` | Vape or cigarette | Yes |
| `edged_weapons` | Visible knife | Yes |
| `falls_medical` | Fall, collapse, person down | Yes |
| `intrusion` | Person in a restricted zone | Yes |
| `unattended_bag` | Abandoned object | Yes |
| `theft` | Theft behaviour in view | Yes |
| `fire_smoke` | Fire or smoke | Licensed module |
| `abuse_patterns` | Abuse pattern | Licensed module |
| `slip_trip_fall` | Slip or trip | Licensed module |
| `loitering` | Lingering in a zone | Licensed module |

The fall module has an extra written rule in `fall_rule.py`, because that decision is checked from joints and velocities rather than from a class name alone. The other modules use their own detectors. This repository does not ship those weights.

---

## Fall, as one module

`fall_rule.py` does not load a network. Image y grows downward and is divided by the frame height. Joints 11 and 12 are the hip midpoint. Joints 5 and 6 are the shoulder line.

| Test | Rule |
| :--- | :--- |
| Descent | Hip vertical velocity at least 0.90 and shoulder velocity at least 0.45, remembered for 2.0 s |
| Fall | Hip at or below 0.72, shoulders at or below 0.60, both speeds at or below 0.08, and the remembered descent |
| Prolonged lying | That still floor posture continues for 60 s |
| Clear | Hip and shoulders leave the floor region |

```bash
python fall_rule.py
```

The printed trace is a schematic, not a recorded person.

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

Four mock cameras start automatically. Alerts rotate through every module above, on the board and in `safety_logs.db`. Those board events are synthetic. They show that a confirmed alert is stored locally, for fall and for the other detectors alike.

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
  fleet --> mods[All licensed detectors]
  mods --> confirm[Confirm 3 frames]
  confirm --> db[(Local SQLite)]
  confirm --> api
  api --> desk[Dashboard / phone / desk]
```

| Piece | File | Role |
| :--- | :--- | :--- |
| Module list | `pipeline_core.py` | All detectors, up to 24 lanes, stride, confirm window, SQLite |
| Fall rule | `fall_rule.py` | Hip and shoulder test used by the fall module only |
| HTTP / WS | `server_vlan.py` | Health, start/stop, incidents, alert ring, demo page |
| Demo UI | `demo.html` | Live board for every module |
| Demo video | `assets/demo.mp4` | Annotated examples of the full set |

Production injects each engine at `invoke_resident_model_slot()`. This repository does not load `.pt` or `.onnx` files.

---

## Numbers this sample stands behind

| Metric | Value |
| :--- | :--- |
| Alert confirmation | 3 consecutive positive frames, for every module |
| Camera lanes on one box | Up to 24 streams |
| Data plane | On-prem SQLite. Cloud is optional. |
| Fall module only | Hip velocity ≥ 0.90, shoulder velocity ≥ 0.45, floor test, then 60 s for prolonged lying |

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
| Neural weights for every detector | The full module list and the alert path |
| Real site names and admin tokens | Generic `CAMPUS-DEMO-01`, `cam-01`… |
| Production stream URLs and API keys | Mock URLs and local SQLite |

---

## Contact

**Modgenix AI Limited** · [info@modgenix.com](mailto:info@modgenix.com) · [modgenix.com](https://modgenix.com)
