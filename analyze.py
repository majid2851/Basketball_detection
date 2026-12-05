"""Detect basketball players, the referee, and the ball.

Red team, white team, referee, and ball each keep one color for the whole clip.

Example:
    .venv\\Scripts\\python analyze.py --source wwe.mp4 --output output\\wwe_analyzed.mp4
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _ram_is_tight() -> bool:
    """CUDA needs a few GB of free system RAM for staging, not just GPU memory."""
    try:
        import psutil
    except ImportError:
        return False
    return psutil.virtual_memory().available < 2.0 * 1024**3


if "--device" not in sys.argv and _ram_is_tight():
    # Hide the GPU before PyTorch loads, or the driver alloc fails and takes the process with it.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

from wwe_vision.basketball import analyze_video


def _names(text: str) -> dict[int, str]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    names = {}
    if len(parts) >= 1:
        names[1] = parts[0].upper()
    if len(parts) >= 2:
        names[2] = parts[1].upper()
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect players, the referee, and the ball, each in its own color.")
    parser.add_argument("--source", default="wwe.mp4", help="Input video. Defaults to wwe.mp4 in this folder.")
    parser.add_argument("--output", default="output/wwe_analyzed.mp4", help="Annotated video path.")
    parser.add_argument("--model", default="yolo11s.pt", help="Ultralytics detection model. yolo11s sees the ball; yolo11n.pt is the small fallback.")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference size. 1280 keeps the ball visible on a vertical clip.")
    parser.add_argument("--conf", type=float, default=0.15, help="Detector confidence. People are filtered again after this.")
    parser.add_argument("--device", default="", help="cuda device index, or cpu. Empty uses the GPU when it exists.")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds.")
    parser.add_argument("--seconds", type=float, default=0.0, help="Only process this many seconds. 0 means the whole clip.")
    parser.add_argument("--stills", default="", help="Also save a jpeg every --still-every frames into this folder.")
    parser.add_argument("--still-every", type=int, default=15)
    parser.add_argument("--names", default="", help='Bottom-bar names, for example "Pose 1,Pose 2".')
    args = parser.parse_args()

    source = Path(args.source)
    if not source.exists():
        raise SystemExit(f"Video not found: {source}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not args.device.strip():
        print("Free RAM is under 2 GB, so this run uses the CPU. Close other apps and the next run will use the GPU.")

    device = args.device.strip()
    if device.isdigit():
        device_value: str | int | None = int(device)
    elif device:
        device_value = device
    else:
        device_value = None

    report = analyze_video(
        source=source,
        output=args.output,
        model_path=args.model,
        imgsz=args.imgsz,
        conf=args.conf,
        device=device_value,
        start=args.start,
        seconds=args.seconds,
        stills=args.stills or None,
        still_every=args.still_every,
        names=_names(args.names),
    )
    if report.get("stopped_early"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
