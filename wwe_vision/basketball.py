"""Detect players, the referee, and the ball, each in a fixed color."""

from __future__ import annotations

import gc
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401
import cv2
import numpy as np

from wwe_vision.jersey import (
    BALL,
    PERSON,
    ROLE_COLOR,
    ROLE_LABEL,
    RoleMemory,
    classify_jersey,
    find_ball,
    looks_like_ball,
    on_court,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKER_YAML = PROJECT_ROOT / "trackers" / "wwe_bytetrack.yaml"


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


def _clock(frame_idx: int, fps: float) -> str:
    total = max(0.0, frame_idx / fps)
    return f"{int(total // 60)}:{int(total % 60):02d}"


def _read_detections(result) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    if boxes.id is None:
        ids = [-(index + 1) for index in range(len(xyxy))]
    else:
        ids = [int(value) for value in boxes.id.cpu().numpy().tolist()]
    found = []
    for index in range(len(xyxy)):
        found.append(
            {
                "id": ids[index],
                "box": xyxy[index].astype(np.float32),
                "conf": float(confs[index]),
                "cls": int(classes[index]),
            }
        )
    return found


def _draw_label(image, text: str, origin: tuple[int, int], color) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.55, 1
    x, y = origin
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thick)
    cv2.rectangle(image, (x - 4, y - text_h - 6), (x + text_w + 6, y + baseline + 2), (0, 0, 0), -1, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), font, scale, color, thick + 1, cv2.LINE_AA)


def _draw_box(image, box, color, label: str) -> None:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
    text_y = y1 - 6
    if text_y < 22:
        text_y = min(height - 8, y2 + 20)
    _draw_label(image, label, (x1, text_y), color)


def _draw_ball(image, box, color) -> None:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    center = (int(np.clip((x1 + x2) * 0.5, 0, width - 1)), int(np.clip((y1 + y2) * 0.5, 0, height - 1)))
    radius = max(8, int(round(0.5 * max(8.0, min(x2 - x1, y2 - y1)))))
    cv2.circle(image, center, radius, color, 3, cv2.LINE_AA)
    _draw_label(image, "BALL", (max(0, center[0] - radius), max(22, center[1] - radius - 4)), color)


def _draw_legend(image) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = 16, 28
    for role in ("RED", "WHITE", "REFEREE", "BALL"):
        color = ROLE_COLOR[role]
        label = ROLE_LABEL[role]
        cv2.rectangle(image, (x, y - 16), (x + 18, y + 2), color, -1, cv2.LINE_AA)
        cv2.putText(image, label, (x + 24, y), font, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, label, (x + 24, y), font, 0.5, color, 1, cv2.LINE_AA)
        (text_w, _), _ = cv2.getTextSize(label, font, 0.5, 1)
        x += 24 + text_w + 18


def select_objects(frame: np.ndarray, detections: list[dict], memory: RoleMemory) -> list[dict]:
    """People on the court, split by jersey, plus the orange ball."""
    height, width = frame.shape[:2]
    chosen = []
    people = []
    for det in detections:
        if det["cls"] == BALL and det["conf"] >= 0.04 and looks_like_ball(frame, det["box"]):
            chosen.append({**det, "role": "BALL"})
        elif det["cls"] == PERSON and det["conf"] >= 0.25 and on_court(det["box"], (width, height)):
            people.append(det)
    people.sort(key=lambda item: float((item["box"][2] - item["box"][0]) * (item["box"][3] - item["box"][1])), reverse=True)
    for det in people[:14]:
        raw = classify_jersey(frame, det["box"])
        role = memory.role(int(det["id"]), raw)
        chosen.append({**det, "role": role})
    balls = [item for item in chosen if item["role"] == "BALL"]
    others = [item for item in chosen if item["role"] != "BALL"]
    if not balls:
        blob = find_ball(frame)
        if blob is not None:
            balls.append({"id": -1, "box": blob, "conf": 0.4, "cls": BALL, "role": "BALL"})
    balls.sort(key=lambda item: item["conf"], reverse=True)
    return others + balls[:1]


def _paint(frame: np.ndarray, objects: list[dict]) -> np.ndarray:
    canvas = frame.copy()
    order = {"RED": 0, "WHITE": 1, "REFEREE": 2, "BALL": 3}
    for item in sorted(objects, key=lambda obj: order.get(obj["role"], 9)):
        color = ROLE_COLOR[item["role"]]
        if item["role"] == "BALL":
            _draw_ball(canvas, item["box"], color)
        else:
            _draw_box(canvas, item["box"], color, ROLE_LABEL[item["role"]])
    _draw_legend(canvas)
    return canvas


def analyze_video(
    source: str | Path,
    output: str | Path,
    model_path: str = "yolo11s.pt",
    imgsz: int = 1280,
    conf: float = 0.15,
    device: str | int | None = None,
    start: float = 0.0,
    seconds: float = 0.0,
    stills: str | Path | None = None,
    still_every: int = 15,
    names: dict | None = None,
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
        if not _memory_error(exc) or "yolo11n.pt" in str(model_path):
            raise
        print("Not enough memory for that model. Switching to yolo11n.pt.")
        model_path = "yolo11n.pt"
        model = YOLO(model_path)

    tracker = str(TRACKER_YAML) if TRACKER_YAML.exists() else "bytetrack.yaml"
    track_args = dict(
        persist=True,
        tracker=tracker,
        conf=conf,
        iou=0.50,
        imgsz=imgsz,
        device=device,
        classes=[PERSON, BALL],
        verbose=False,
        max_det=40,
    )
    memory = RoleMemory()
    counts: Counter = Counter()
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
            except (cv2.error, RuntimeError) as exc:
                if processed != 0 or not _memory_error(exc):
                    if isinstance(exc, cv2.error) and "memory" in str(exc).lower():
                        stopped_early = "Stopped early because the PC ran out of memory."
                        break
                    raise
                print("Not enough free memory for that model. Switching to yolo11n.pt.")
                model_path = "yolo11n.pt"
                model = YOLO(model_path)
                results = model.track(frame, **track_args)
            objects = select_objects(frame, _read_detections(results[0]), memory)
            del results
            for item in objects:
                counts[item["role"]] += 1
            drawn = _paint(frame, objects)
            del frame
            writer.write(drawn)
            if still_dir is not None and still_every > 0 and processed % still_every == 0:
                cv2.imwrite(str(still_dir / f"frame_{frame_idx:05d}.jpg"), drawn, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            del drawn
            if processed % 15 == 0:
                gc.collect()
            processed += 1
            if processed == 1 or processed % max(1, int(round(fps))) == 0:
                elapsed = time.perf_counter() - started
                speed = processed / elapsed if elapsed else 0.0
                tags = {"RED": "RED", "WHITE": "WHT", "REFEREE": "REF", "BALL": "BALL"}
                summary = "  ".join(f"{tags[role]}:{counts[role]}" for role in tags if counts[role])
                print(f"{_clock(frame_idx, fps)}  {processed} frames  {speed:.1f} fps  {summary}".rstrip())
            frame_idx += 1
    finally:
        writer.release()
        capture.release()

    report = {
        "source": str(source),
        "model": model_path,
        "fps": fps,
        "frames_processed": processed,
        "role_frames": {role: counts[role] for role in ("RED", "WHITE", "REFEREE", "BALL")},
        "colors": {role: list(ROLE_COLOR[role]) for role in ROLE_COLOR},
    }
    if stopped_early:
        report["stopped_early"] = stopped_early
        print(stopped_early)
    destination = Path(events_path) if events_path else output.with_name(output.stem + "_events.json")
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["output"] = str(output)
    report["events_path"] = str(destination)
    print("\nDetections, in frames")
    for role in ("RED", "WHITE", "REFEREE", "BALL"):
        print(f"  {ROLE_LABEL[role]}: {counts[role]}")
    print(f"Saved {output}")
    return report
