# 🛡️ ModSense: On-Premises Edge Computer Vision Analytics Engine

<p align="center">
  <!-- Drop your MP4 at assets/demo.mp4 (see “How to add the demo video” below). -->
  <video src="assets/demo.mp4" width="100%" controls playsinline muted loop>
    Your browser does not support the video tag.
    <a href="assets/demo.mp4">Download the ModSense demo</a>
  </video>
</p>

<p align="center">
  <em>Live edge pipeline demo — annotated detections on campus CCTV / upload streams</em><br/>
  <!-- Fallback poster link if GitHub strips &lt;video&gt; in some views: -->
  <a href="assets/demo.mp4"><strong>▶ Watch / download demo.mp4</strong></a>
</p>

> 💡 **Product Vision:** This portfolio maps the architectural layout of the ModSense safety platform. The system processes up to 24 parallel CCTV network channels entirely on-premises, decoupling the data pipeline from wide-area cloud connections to guarantee absolute data privacy compliance under the Hong Kong PDPO framework.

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

This repository exposes our production-grade plumbing frameworks, sanitizing proprietary deep-learning weights parameters to demonstrate system capability:

* `pipeline_core.py` — Asynchronous daemon camera tracking threads utilizing an adaptive frame-skipping stride matrix.
* `server_vlan.py` — Headless FastAPI backend infrastructure broadcasting instantaneous JSON warning tokens via high-speed WebSockets.

```bash
pip install -r requirements.txt
python server_vlan.py
# → http://127.0.0.1:8765/health
# → http://127.0.0.1:8765/docs
```

---

## 🎬 How to add the demo video

GitHub **does not** play a bare `src="https://github.com"` tag — you must point at a real media file.

### Option A — Commit a short MP4 into this repo (simplest)

1. Keep the clip **under ~25 MB** (GitHub warns above 50 MB; hard block at 100 MB).
2. Copy it here:

```powershell
mkdir assets -Force
copy "C:\path\to\your\demo.mp4" "G:\2026\Business\ModSense-portfolio\assets\demo.mp4"
```

3. Commit and push:

```powershell
git add assets/demo.mp4 README.md
git commit -m "Add portfolio demo video to README"
git push
```

The `<video src="assets/demo.mp4">` block at the top of this README will then play on github.com.

### Option B — Upload via GitHub (no large git blob)

1. Open any Issue on this repo → drag-and-drop the MP4 into the comment box.
2. GitHub returns a URL like:  
   `https://github.com/user-attachments/assets/xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`
3. Replace the video tag with:

```html
<video src="https://github.com/user-attachments/assets/YOUR-ID-HERE" width="100%" controls playsinline muted loop></video>
```

### Option C — YouTube / Streamable (best for long demos)

1. Upload privately or unlisted.
2. Put a thumbnail in `assets/demo-poster.png` and link out:

```markdown
[![ModSense Demo](assets/demo-poster.png)](https://youtu.be/YOUR_VIDEO_ID)
```

---

## 🔐 Sanitization note

Proprietary model weights, API keys, customer RTSP credentials, and training datasets are **not** included. Inference is stubbed with:

```python
# [PROPRIETARY WORK] Your custom YOLOv8 model inference runs here locally
```
