"""Run YOLO pose on a wrestling video and draw the fighter overlay."""

from __future__ import annotations

import gc
import json
import os
import time
from collections import Counter, deque
from pathlib import Path

# Torch has to load before OpenCV on Windows. The other order can crash the process.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401
import cv2
import numpy as np

from wwe_vision.geometry import CONF_DRAW, body_scale, trim_limbs
from wwe_vision.overlay import render
from wwe_vision.pose import StrikeTracker, classify_pose
from wwe_vision.select import KeypointSmoother, SlotBank, filter_people

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKER_YAML = PROJECT_ROOT / "trackers" / "wwe_bytetrack.yaml"


def clock_text(frame_idx: int, fps: float) -> str:
    total = max(0.0, frame_idx / fps)
    minutes = int(total // 60)
    seconds = int(total % 60)
    return f"{minutes}:{seconds:02d}"


def detections_from_result(result, frame_idx: int) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    if boxes.id is None:
        ids = [-(frame_idx * 100 + index + 1) for index in range(len(xyxy))]
    else:
        ids = [int(value) for value in boxes.id.cpu().numpy().tolist()]
    if result.keypoints is None:
        keypoints = np.zeros((len(xyxy), 17, 3), dtype=np.float32)
    else:
        keypoints = result.keypoints.data.cpu().numpy()
    detections = []
    for index in range(len(xyxy)):
        detections.append(
            {
                "id": ids[index],
                "box": xyxy[index].astype(np.float32),
                "conf": float(confs[index]),
                "kpts": keypoints[index].astype(np.float32),
            }
        )
    return detections


class FightAnalyzer:
    def __init__(self, fps: float, frame_wh: tuple[int, int], names: dict[int, str] | None = None):
        self.fps = fps if fps and fps > 1 else 30.0
        self.frame_wh = frame_wh
        self.names = names or {}
        self.slots = SlotBank()
        self.smoother = KeypointSmoother()
        self.strikes = StrikeTracker(self.fps)
        self.pose_hist = {1: deque(maxlen=8), 2: deque(maxlen=8)}
        self.box_prev: dict[int, np.ndarray] = {}
        self.pose_counts: dict[int, Counter] = {1: Counter(), 2: Counter()}
        self.pose_changes: list[dict] = []
        self.last_pose: dict[int, str] = {}
        self._last_measured: list[dict] = []
        self.last_raw = 0
        self.last_kept = 0

    def step(self, frame: np.ndarray, frame_idx: int, detections: list[dict]) -> np.ndarray:
        height, width = frame.shape[:2]
        self.frame_wh = (width, height)
        self.last_raw = len(detections)
        filtered = filter_people(detections, self.frame_wh)
        self.last_kept = len(filtered)
        assignments = self.slots.update(filtered)

        drawn = []
        measured = []
        seen = set()
        for slot, det, continued in assignments:
            seen.add(slot)
            if not continued:
                self.smoother.reset(slot)
                self.strikes.reset_slot(slot)
                self.pose_hist[slot].clear()
                self.last_pose.pop(slot, None)
                self.box_prev.pop(slot, None)
            box = self._smooth_box(slot, det["box"])
            smooth, fresh = self.smoother.apply(slot, det["kpts"], box)
            # Hide joints that stretched onto the other body before labeling or drawing.
            visible = trim_limbs(smooth, box)
            fresh = fresh & (visible[:, 2] >= CONF_DRAW)
            record = {
                "slot": slot,
                "box": box,
                "conf": det["conf"],
            }
            measured.append(
                {
                    **record,
                    "kpts": visible,
                    "fresh": fresh,
                    "scale": body_scale(visible, box),
                }
            )
            drawn.append({**record, "kpts": visible, "pose": "STANDING"})

        self._last_measured = measured
        striking = self.strikes.update(frame_idx, measured)
        by_slot = {person["slot"]: person for person in measured}
        for person in drawn:
            other = next((item for item in measured if item["slot"] != person["slot"]), None)
            raw_pose = classify_pose(
                person["kpts"],
                person["box"],
                self.frame_wh,
                None if other is None else other["box"],
                None if other is None else by_slot[other["slot"]]["kpts"],
                person["slot"] in striking,
            )
            pose = self._smooth_pose(person["slot"], raw_pose)
            person["pose"] = pose
            self.pose_counts[person["slot"]][pose] += 1
            if self.last_pose.get(person["slot"]) != pose:
                self.pose_changes.append(
                    {
                        "frame": frame_idx,
                        "time": round(frame_idx / self.fps, 3),
                        "slot": person["slot"],
                        "pose": pose,
                    }
                )
                self.last_pose[person["slot"]] = pose

        markers = {person["slot"]: self.strikes.marker(person["slot"], frame_idx) for person in drawn}
        return render(
            frame,
            drawn,
            self.strikes.banner(frame_idx),
            clock_text(frame_idx, self.fps),
            self.names,
            markers,
        )

    def _smooth_box(self, slot: int, box) -> np.ndarray:
        current = np.asarray(box, dtype=np.float32)
        previous = self.box_prev.get(slot)
        if previous is None:
            self.box_prev[slot] = current.copy()
            return current
        # Glide the rectangle. A raw box jitters a few pixels every frame.
        blended = 0.55 * current + 0.45 * previous
        self.box_prev[slot] = blended
        return blended

    def _smooth_pose(self, slot: int, pose: str) -> str:
        history = self.pose_hist[slot]
        history.append(pose)
        if pose == "STRIKING":
            return "STRIKING"
        winner, votes = Counter(history).most_common(1)[0]
        held = self.last_pose.get(slot)
        # Keep the label until the new one actually leads, so it does not flicker.
        if held and held != winner and history.count(held) >= votes - 1:
            return held
        return winner

    def finish(self, frame_idx: int) -> None:
        self.strikes.finish(frame_idx, self._last_measured)

    def report(self, source: str, model: str, frames: int) -> dict:
        strike_counts: dict[str, dict[str, int]] = {}
        for event in self.strikes.events:
            kind = strike_counts.setdefault(event["kind"], {"LANDED": 0, "MISSED": 0})
            kind[event["result"]] = kind.get(event["result"], 0) + 1
        pose_seconds = {
            str(slot): {name: round(count / self.fps, 2) for name, count in counter.items()}
            for slot, counter in self.pose_counts.items()
            if counter
        }
        return {
            "source": source,
            "model": model,
            "fps": self.fps,
            "frames_processed": frames,
            "pose_seconds": pose_seconds,
            "pose_changes": self.pose_changes,
            "strikes": self.strikes.events,
            "strike_counts": strike_counts,
        }


def _open_writer(path: Path, fps: float, size: tuple[int, int]):
    for codec in ("mp4v", "avc1", "H264"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f"Could not open a video writer for {path}")


def _memory_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "not enough memory" in text


def analyze_video(
    source: str | Path,
    output: str | Path,
    model_path: str = "yolo11s-pose.pt",
    imgsz: int = 640,
    conf: float = 0.20,
    device: str | int | None = None,
    start: float = 0.0,
    seconds: float = 0.0,
    stills: str | Path | None = None,
    still_every: int = 15,
    names: dict[int, str] | None = None,
    events_path: str | Path | None = None,
) -> dict:
    from ultralytics import YOLO

    source = Path(source)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    still_dir = Path(stills) if stills else None
    if still_dir is not None:
        still_dir.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = 0 if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
    if device != "cpu" and torch.cuda.device_count() == 0:
        device = "cpu"
    try:
        gpu_name = torch.cuda.get_device_name(0) if device != "cpu" else "CPU"
    except (AssertionError, RuntimeError):
        device = "cpu"
        gpu_name = "CPU"

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    start_frame = max(0, int(round(start * fps)))
    if seconds and seconds > 0:
        end_frame = min(total_frames or 10**9, start_frame + max(1, int(round(seconds * fps))))
    else:
        end_frame = total_frames or 10**9
    if start_frame:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    print(f"Video   {source.name}  {width}x{height}  {fps:.2f} fps  frames {start_frame}-{end_frame}")
    print(f"Model   {model_path}  imgsz {imgsz}  device {gpu_name}")

    try:
        model = YOLO(model_path)
    except RuntimeError as exc:
        if not _memory_error(exc) or "yolo11n-pose" in str(model_path):
            raise
        print("Not enough memory for that model. Switching to yolo11n-pose.")
        model_path = "yolo11n-pose.pt"
        model = YOLO(model_path)
    tracker = str(TRACKER_YAML) if TRACKER_YAML.exists() else "bytetrack.yaml"
    track_args = dict(
        persist=True,
        tracker=tracker,
        conf=conf,
        iou=0.45,
        imgsz=imgsz,
        device=device,
        classes=[0],
        verbose=False,
        max_det=30,
    )
    analyzer = FightAnalyzer(fps, (width, height), names)
    writer, codec = _open_writer(output, fps, (width, height))
    print(f"Writer  {output.name}  codec {codec}")

    frame_idx = start_frame
    processed = 0
    started = time.perf_counter()
    stopped_early = ""
    try:
        while frame_idx < end_frame:
            try:
                ok, frame = capture.read()
            except cv2.error as exc:
                if "memory" not in str(exc).lower():
                    raise
                stopped_early = "Stopped early because the PC ran out of memory."
                break
            if not ok:
                break
            try:
                results = model.track(frame, **track_args)
            except cv2.error as exc:
                if "memory" not in str(exc).lower():
                    raise
                stopped_early = "Stopped early because the PC ran out of memory."
                break
            except RuntimeError as exc:
                if processed != 0 or not _memory_error(exc):
                    raise
                print("Not enough free memory for that model. Switching to yolo11n-pose.")
                model_path = "yolo11n-pose.pt"
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                model = YOLO(model_path)
                results = model.track(frame, **track_args)
            detections = detections_from_result(results[0], frame_idx)
            del results
            drawn = analyzer.step(frame, frame_idx, detections)
            del frame, detections
            writer.write(drawn)
            if still_dir is not None and still_every > 0 and processed % still_every == 0:
                cv2.imwrite(
                    str(still_dir / f"frame_{frame_idx:05d}.jpg"),
                    drawn,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 90],
                )
            del drawn
            if processed % 15 == 0:
                gc.collect()
            processed += 1
            if processed == 1 or processed % max(1, int(round(fps))) == 0:
                elapsed = time.perf_counter() - started
                speed = processed / elapsed if elapsed > 0 else 0.0
                poses = "  ".join(
                    f"P{slot}:{analyzer.last_pose.get(slot, '-')}" for slot in (1, 2) if slot in analyzer.last_pose
                )
                print(
                    f"{clock_text(frame_idx, fps)}  {processed} frames  {speed:.1f} fps  "
                    f"det {analyzer.last_kept}/{analyzer.last_raw}  {poses}".rstrip()
                )
            frame_idx += 1
    finally:
        analyzer.finish(frame_idx)
        writer.release()
        capture.release()

    report = analyzer.report(str(source), model_path, processed)
    if stopped_early:
        report["stopped_early"] = stopped_early
        print(stopped_early)
        print("Close other apps to free RAM, then run the same command again.")
    destination = Path(events_path) if events_path else output.with_name(output.stem + "_events.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["output"] = str(output)
    report["events_path"] = str(destination)
    _print_summary(report)
    return report


def _print_summary(report: dict) -> None:
    print("\nPose time")
    for slot, poses in report["pose_seconds"].items():
        parts = ", ".join(f"{name} {seconds:.1f}s" for name, seconds in sorted(poses.items(), key=lambda item: -item[1]))
        print(f"  Pose {slot}: {parts}")
    if report["strike_counts"]:
        print("Strikes")
        for kind, counts in report["strike_counts"].items():
            print(f"  {kind}: {counts.get('LANDED', 0)} landed, {counts.get('MISSED', 0)} missed")
    else:
        print("Strikes  none in this segment")
    print(f"Saved {report['output']}")
    print(f"Saved {report['events_path']}")
