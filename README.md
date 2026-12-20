# ModSense: Adaptive-Stride Multi-Stream Orchestration and Hybrid Neuro-Symbolic Verification for Air-Gapped Edge Video Analytics

Manuscript under preparation for **IEEE Transactions on Artificial Intelligence (IEEE TAI)**.

One edge box keeps up to 24 camera lanes on the local network. A stride scheduler decides which frames reach the resident detector slots. A detection becomes an incident only after 3 consecutive positive stride ticks. The fall slot is not a class name: `fall_rule.py` is a kinematic state machine on the hip and shoulder. Face and head pixels are discarded before a frame buffer can be logged. This repository does not ship weights, site recordings, or live stream credentials.

Repository: https://github.com/Dr-irshad/ModSense-portfolio

**Author:** Dr. Muhammad Irshad Ibrahim

## Contributions

1. **Adaptive frame-striding.** With \(N\) active lanes the stride is \(2\) when \(N \le 4\), and \(\min(2 + \lfloor N/4 \rfloor, 8)\) otherwise (`adaptive_stride` in `pipeline_core.py`).
2. **Resident detector slots and 3-frame temporal consensus.** Each lane calls `invoke_resident_model_slot`. An incident is written only when the triggered streak reaches `CONFIRM_FRAMES = 3`.
3. **Neuro-symbolic kinematic state machine.** `fall_rule.py` remembers a descent for 2.0 s, then requires a still floor posture before the stored label becomes `fall` or `prolonged`.
4. **Ephemeral privacy masking.** `privacy_mask=True` (the default) blacks out COCO-17 joints 0–4 and drops the raster before logging. SQLite stores the label, not the pixels.
5. **On-premises lesson model.** After the pose and behavior stages, the primary-school profile asks loopback Ollama for one short sentence. The implemented tag is `gemma3:4b`. The language model does not emit the safety alert.

## Reproducibility and profiling

```bash
pip install -r requirements.txt
python fall_rule.py --verify
python server_vlan.py --benchmark
python server_vlan.py --conference-demo
```

`--verify` prints the state-transition log for one synthetic joint trajectory: Descent, Fall, Prolonged lying, then Clear. It does not read a video. `--benchmark` profiles uniform stride 1 against adaptive stride at 1, 4, 8, 16, and 24 simulated lanes. The report is JSON, Markdown, and a LaTeX tabular with FPS, mean / p95 / p99 tick latency, CPU seconds, and resident-set size. Resident weights are not loaded, so those figures are not a detector measurement. The manuscript draft is `paper/main_tai.tex`. `--conference-demo` serves `demo.html` at http://127.0.0.1:8765 with a deterministic synthetic replay.

`MODSENSE_DEMO=0` returns an empty slot result (`weights-not-in-repo`). `MODSENSE_AUTOSTART=0` waits until the fleet is started. The mock stream URL is `rtsp://192.168.1.X/stream` and the site code is `CAMPUS-DEMO-01`.

## Kinematic fall rule

Image \(y\) grows downward and is already divided by the frame height. Joints 11 and 12 are the hip midpoint. Joints 5 and 6 are the shoulder line. A descent velocity is positive.

| Phase | Rule in `fall_rule.py` | Stored label |
| --- | --- | --- |
| Descent | Hip velocity \(\ge 0.90\) and shoulder velocity \(\ge 0.45\), remembered for 2.0 s | `clear` until the floor test passes. The memory bit is `descent_remembered` |
| Fall | Hip \(y \ge 0.72\), shoulder \(y \ge 0.60\), both speeds \(\le 0.08\), and the descent memory | `fall` |
| Prolonged lying | That still floor posture continues for 60 s | `prolonged` |
| Clear | Hip and shoulders leave the floor region | `clear` |

## Pipeline

```text
local cameras (≤ 24)
  → adaptive stride
  → privacy mask on head joints 0–4 when a raster is present
  → resident detector slots
  → 3-frame consensus
  → on-prem SQLite (labels only)
```

The fall slot's symbolic check is `fall_rule.py`. The fleet loop confirms slot scores. It does not invent joint velocities. `python fall_rule.py --verify` is the kinematic check.

| Piece | File | Role |
| --- | --- | --- |
| Slots, stride, consensus, mask | `pipeline_core.py` | Up to 24 lanes, stride, confirm window, privacy mask, SQLite |
| Fall rule | `fall_rule.py` | Hip and shoulder kinematic machine |
| HTTP / WebSocket | `server_vlan.py` | Health, fleet start/stop, `--benchmark`, `--conference-demo` |
| Demo UI | `demo.html` | Board for the synthetic replay |
| Cognitive layer | `cognitive_runtime.py` | Loopback Ollama, default `gemma3:4b`, local lesson fallback |
| Pose reference | `src/pose_estimator.py`, `src/tracker.py`, `src/kinematics.py`, `src/classifier.py` | Letterbox, COCO-17, IoU coast, fall gates |

Production replaces the body of `invoke_resident_model_slot()`. This sample never loads `.pt` or `.onnx` files.

## Cognitive layer

The detector and the fall rule decide what happened in the frame. The language model writes the lesson sentence for a child. It does not decide fight, knife, or fall alerts.

`cognitive_runtime.py` accepts only Gemma and Phi-4 tags. The default is `gemma3:4b`. `MODSENSE_OLLAMA_MODEL=phi4` switches the family. Any other name is replaced by `gemma3:4b`. The generate URL is `http://127.0.0.1:11434/api/generate`. A non-loopback `MODSENSE_OLLAMA_HOST` is refused. The reply is JSON with `text_content` under 20 words and a local illustration keyword. If Ollama is down, or the reply is prose, the command keeps the local sentence.

```bash
python cognitive_demo.py --probe
python cognitive_demo.py --tool quiz --prompt "plants need light"
```

`--probe` prints whether `127.0.0.1:11434` answers and whether `gemma3:4b` is installed. Exit code 2 means the daemon is not reachable. The lesson command still returns a pair, with `source` set to `ollama` or `local`.

The language model is an addition to the camera pipeline. A short prompt becomes one sentence under 20 words and a local illustration keyword, so the child-facing line and the picture arrive together. If Ollama is down, the sample keeps the local sentence and the lesson can continue. The call stays on the machine. Fight, knife, and fall alerts stay on the detector slots and `fall_rule.py`, so a lesson request does not become a safety decision.

No lesson-quality score or time-saving measurement is recorded here. The result this sample can show is the pair itself: a short sentence and a local picture keyword.

## Pose reference

`demo.py` is the markerless pose path: letterbox, COCO-17 joints, greedy IoU tracking at 0.32 with a 2.5 s coast, torso-frame kinematics, and the same hip and shoulder fall gates as `fall_rule.py`. Weights are not in this repository.

```bash
pip install -r requirements-pose.txt
python demo.py --source path\to\clip.mp4 --weights path\to\yolox_pose.pt --conf 0.25
```

No pose accuracy, MOTA, or classification F1 is reported here.

The ICCV draft that names the loopback tag is `paper/modsense_iccv2027.tex`.

## Citation

```bibtex
@article{ibrahim2027modsense,
  author  = {Muhammad Irshad Ibrahim},
  title   = {ModSense: Adaptive-Stride Multi-Stream Orchestration and Hybrid Neuro-Symbolic Verification for Air-Gapped Edge Video Analytics},
  journal = {IEEE Transactions on Artificial Intelligence},
  year    = {2027},
  note    = {Manuscript under preparation.}
}
```
