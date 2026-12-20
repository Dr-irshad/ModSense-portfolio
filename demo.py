"""Command-line demo for the markerless pose reference pipeline.

Run from the ModSense directory:

    python demo.py --source path\\to\\video.mp4 --weights weights\\yolox_pose.pt --conf 0.25 --save-vis
    python demo.py --source 0 --weights weights\\yolox_pose.pt

``--source`` is a video file or a webcam index. ``--weights`` is a COCO-17
``.pt`` checkpoint or a TensorRT ``.engine``. ``--conf`` is the detection
confidence. ``--save-vis`` writes an annotated video under ``outputs/``.

This script loads only the checkpoint you pass.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import BehaviorClassifier, BehaviorReading  # noqa: E402
from src.kinematics import KinematicTracker  # noqa: E402
from src.pose_estimator import COCO_17_EDGES, PoseEstimator  # noqa: E402
from src.tracker import Detection, IoUTracker, Track  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Markerless pose, tracking, kinematics, and behavior demo")
    parser.add_argument("--source", required=True, help="Video file path, or a webcam index such as 0")
    parser.add_argument(
        "--weights",
        default="weights/yolox_pose.pt",
        help="COCO-17 pose checkpoint (.pt) or TensorRT engine (.engine). Default: weights/yolox_pose.pt",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold (default 0.25)")
    parser.add_argument("--save-vis", action="store_true", help="Write an annotated MP4 to outputs/")
    return parser.parse_args(argv)


def resolve_weights(raw: str) -> Path:
    path = Path(raw)
    if path.is_file():
        return path
    rooted = ROOT / raw
    if rooted.is_file():
        return rooted
    return rooted


def open_capture(source: str) -> tuple[cv2.VideoCapture, bool]:
    if source.isdigit():
        return cv2.VideoCapture(int(source)), True
    path = Path(source)
    if not path.is_file():
        rooted = ROOT / source
        if rooted.is_file():
            path = rooted
    return cv2.VideoCapture(str(path)), False


def draw_tracks(
    frame: np.ndarray,
    tracks: list[Track],
    readings: dict[int, BehaviorReading],
) -> np.ndarray:
    canvas = frame.copy()
    for track in tracks:
        color = (80, 80, 80) if track.coasting else (40, 180, 60)
        x1, y1, x2, y2 = (int(track.x1), int(track.y1), int(track.x2), int(track.y2))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        reading = readings.get(track.track_id)
        label = "upright"
        if reading is not None:
            label = reading.label
            if reading.contact:
                label = f"{label} + rapid_close_contact"
            if reading.neural_label:
                label = f"{label} / {reading.neural_label}"
        if track.coasting:
            label = f"coast ({label})"
        cv2.putText(
            canvas,
            f"id {track.track_id}  {label}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        joints = track.keypoints
        if track.coasting or joints is None or joints.shape[0] < 17:
            continue
        for start, end in COCO_17_EDGES:
            if float(joints[start, 2]) < 0.20 or float(joints[end, 2]) < 0.20:
                continue
            p1 = (int(joints[start, 0]), int(joints[start, 1]))
            p2 = (int(joints[end, 0]), int(joints[end, 1]))
            cv2.line(canvas, p1, p2, (30, 140, 255), 2)
        for index in range(17):
            if float(joints[index, 2]) < 0.20:
                continue
            center = (int(joints[index, 0]), int(joints[index, 1]))
            cv2.circle(canvas, center, 3, (255, 255, 255), -1)
    return canvas


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    weights = resolve_weights(args.weights)
    estimator = PoseEstimator(weights, conf=float(args.conf))
    try:
        backend = estimator.load()
    except (FileNotFoundError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        print(
            "Weights live in the weights/ directory and are gitignored. "
            "The pose demo expects weights/yolox_pose.pt, with an optional "
            "weights/yolox_pose_fp16.engine when TensorRT is installed. "
            "See README.md.",
            file=sys.stderr,
        )
        return 1

    capture, webcam = open_capture(args.source)
    if not capture.isOpened():
        print(f"Could not open source {args.source}", file=sys.stderr)
        return 1

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1.0:
        fps = 30.0
    tracker = IoUTracker()
    kinematics = KinematicTracker()
    classifier = BehaviorClassifier()
    writer: cv2.VideoWriter | None = None
    label_counts: Counter[str] = Counter()
    frame_index = 0
    window = "ModSense pose demo"
    show = True

    print(f"backend={backend} device={estimator.device} conf={estimator.conf} fps_clock={fps:.2f}")
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        height, width = frame.shape[:2]
        timestamp = frame_index / fps
        people = estimator.predict(frame)
        detections = [
            Detection(
                x1=person.box_xyxy[0],
                y1=person.box_xyxy[1],
                x2=person.box_xyxy[2],
                y2=person.box_xyxy[3],
                confidence=person.confidence,
                keypoints=person.keypoints,
            )
            for person in people
        ]
        tracks = tracker.update(detections, timestamp)
        live_ids = {track.track_id for track in tracks}
        for track_id in list(kinematics._memory):
            if track_id not in live_ids:
                kinematics.drop(track_id)
        samples = [
            kinematics.update(
                track.track_id,
                track.keypoints,
                width=width,
                height=height,
                timestamp=timestamp,
                coasting=track.coasting,
            )
            for track in tracks
        ]
        readings = {item.track_id: item for item in classifier.update(samples, timestamp)}
        for reading in readings.values():
            label_counts[reading.label] += 1
            if reading.contact:
                label_counts["rapid_close_contact"] += 1
        canvas = draw_tracks(frame, tracks, readings)
        if args.save_vis:
            if writer is None:
                out_dir = ROOT / "outputs"
                out_dir.mkdir(parents=True, exist_ok=True)
                stem = "webcam" if webcam else Path(args.source).stem
                out_path = out_dir / f"{stem}_pose.mp4"
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
                print(f"writing {out_path}")
            writer.write(canvas)
        if show:
            try:
                cv2.imshow(window, canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:
                show = False
        frame_index += 1
        if frame_index % 30 == 0:
            summary = ", ".join(f"{track.track_id}:{readings[track.track_id].label}" for track in tracks)
            print(f"frame {frame_index} tracks={len(tracks)} {summary}")

    capture.release()
    if writer is not None:
        writer.release()
    if show:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    print(f"frames={frame_index} label_counts={dict(label_counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
