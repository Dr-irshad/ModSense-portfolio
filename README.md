<p align="center">
  <img src="assets/logo.png" alt="ModSense — AI Security Platform" width="280"/>
</p>

<h1 align="center">ModSense</h1>
<p align="center"><strong>On-Premises Edge Computer Vision Analytics Engine</strong><br/>
<em>AI Security Platform</em></p>

<p align="center">
  <video
    src="https://raw.githubusercontent.com/Dr-irshad/ModSense-portfolio/main/assets/demo.mp4"
    width="100%"
    controls
    playsinline
    muted
    loop
    preload="metadata">
  </video>
</p>

<p align="center">
  <a href="https://github.com/Dr-irshad/ModSense-portfolio/raw/main/assets/demo.mp4"><strong>▶ Open demo video</strong></a>
  &nbsp;·&nbsp;
  <a href="https://raw.githubusercontent.com/Dr-irshad/ModSense-portfolio/main/assets/demo.mp4"><strong>Direct MP4 link</strong></a>
</p>

> 💡 **Product Vision:** This portfolio maps the architectural layout of the ModSense safety platform. The system processes up to 24 parallel CCTV network channels entirely on-premises, decoupling the data pipeline from wide-area cloud connections to guarantee absolute data privacy compliance under the Hong Kong PDPO framework.

---

## 🔒 Public Concept Spec — Compliance Boundaries

This repository is a **standardized public architecture sample** for institutional review (Cyberport / HKSTP / Sense AI panels). It intentionally exposes **plumbing only**.

| Locked | Allowed |
| :--- | :--- |
| Neural weights (`.pt` / `.onnx` / `.engine`) | Thread / queue / VLAN orchestration |
| Detector / model source code | Encrypted resident-layer placeholder only |
| Real school names / admin tokens | Generic `CAMPUS-DEMO-01`, `cam-XX` |
| Production RTSP / cloud API keys | `rtsp://192.168.1.X/stream`, `safety_logs.db` |
| Private Git history from production | Fresh public commit history only |

Sealed inference site (every call path):

```python
# [PROPRIETARY MODEL RESIDENT LAYER - ENCRYPTED]
```

---

## 📊 System Architecture & Local VLAN Routing Topology

```text
   [Campus CCTV Camera Array] ──(24x RTSP Streams over VLAN)──> [On-Premises Edge Box]
                                                                        │
                                                            ┌───────────┴───────────┐
                                                            ▼                       ▼
                                                [MonitorPipeline Thread]   [Headless FastAPI Core]
                                                (Adaptive Stride Loop)     (Asynchronous WebSockets)
                                                            │                       │
                                                            ▼                       ▼
                                                [Local Inference Layer] ──> [Secure JSON Push API]
                                                ([PROPRIETARY WORK ENGINE])         │
                                                                                    ▼
                                                                        [Walking Teacher's Phone]
                                                                        (Instant Local Web Link)
```

---

## ⚡ Technical Key Performance Indicators (KPIs)

| Performance Metric | Target Baseline Vector | Technical Implementation |
| :--- | :--- | :--- |
| **Inference Latency** | **$<10$ milliseconds** | Memory-mapped tensor optimizations. |
| **Frame Decoding Overhead** | **$0\%$ CPU Thread Lock** | Decoupled background frame-grabbing thread queues. |
| **Data Transmission Security** | **$100\%$ Cloud-Immune** | Localized SQLite log files and private VLAN routing. |

---

## 📂 Sanitized Implementation Modules

* `pipeline_core.py` — Up to **24** daemon camera lanes, adaptive stride matrix, edge geometry gate, sealed AI stub, local SQLite evidence.
* `server_vlan.py` — Headless FastAPI matrix: health, fleet start/stop, incident CRUD, alert ring, MJPEG placeholder, WebSocket fan-out with drop-oldest backpressure.

```bash
pip install -r requirements.txt
python server_vlan.py
# → http://127.0.0.1:8765/health
# → http://127.0.0.1:8765/docs
# POST /api/v1/monitor/start  {"channel_count": 4}
```

---

## 🔐 Sanitization attestation

No proprietary model artifacts, dataset paths, customer site YAML, security tokens, or private API routing endpoints are present in this public tree. Operators evaluating this repository are reviewing **orchestration competency**, not the licensed industrial AI brain.
