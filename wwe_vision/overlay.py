"""Draw the broadcast pose overlay: colored skeleton, label, strike marker, banner."""

from __future__ import annotations

import numpy as np
import cv2

from wwe_vision.geometry import (
    BONES,
    CONF_DRAW,
    CONF_FACE,
    L_EYE,
    L_HIP,
    L_SHOULDER,
    NOSE,
    R_EYE,
    R_HIP,
    R_SHOULDER,
    complete_eyes,
    dist,
    kp_ok,
    midpoint,
)

# Pose 1 is cyan, Pose 2 is red-orange, same roles as the reference frame.
SLOT_COLORS = {
    1: (255, 255, 0),
    2: (45, 55, 255),
}
STRIKE_YELLOW = (0, 255, 255)


def _pt(point, width: int, height: int) -> tuple[int, int]:
    return (
        int(np.clip(point[0], 0, width - 1)),
        int(np.clip(point[1], 0, height - 1)),
    )


def _text(image, text: str, origin: tuple[int, int], scale: float, color, thickness: int = 1) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = origin
    cv2.putText(image, text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_eyes(image, kpts, color, box_span: float) -> None:
    """White eyes with a dark pupil, drawn on top of the skeleton."""
    height, width = image.shape[:2]
    radius = int(np.clip(round(box_span * 0.045), 5, 11))

    def _eye(index: int):
        if not kp_ok(kpts, index, CONF_FACE):
            return None
        return _pt(kpts[index], width, height)

    left, right = _eye(L_EYE), _eye(R_EYE)
    if left is not None and right is not None:
        cv2.line(image, left, right, color, 2, cv2.LINE_AA)
    if kp_ok(kpts, NOSE, CONF_FACE):
        nose = _pt(kpts[NOSE], width, height)
        for eye in (left, right):
            if eye is not None:
                cv2.line(image, nose, eye, color, 2, cv2.LINE_AA)
    pupil = max(2, radius // 3)
    for eye in (left, right):
        if eye is None:
            continue
        cv2.circle(image, eye, radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, eye, radius, color, 2, cv2.LINE_AA)
        cv2.circle(image, eye, pupil, (15, 15, 15), -1, cv2.LINE_AA)


def draw_fighter(image, fighter: dict, marker) -> None:
    height, width = image.shape[:2]
    color = SLOT_COLORS.get(fighter["slot"], (255, 255, 255))
    box = fighter["box"]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    kpts = complete_eyes(fighter["kpts"], box)
    box_w = max(12.0, float(box[2] - box[0]))
    box_h = max(12.0, float(box[3] - box[1]))
    box_span = min(box_w, box_h)
    longest = max(box_w, box_h)
    radius = max(3, int(round(box_span * 0.018)))
    thick = max(2, int(round(box_span * 0.010)))
    # A joint glued onto the other wrestler draws a line across the frame. Leave it off.
    pad_x, pad_y = 0.16 * box_w, 0.12 * box_h

    def _on_body(index: int) -> bool:
        if not kp_ok(kpts, index, CONF_DRAW):
            return False
        px, py = float(kpts[index, 0]), float(kpts[index, 1])
        return (x1 - pad_x) <= px <= (x2 + pad_x) and (y1 - pad_y) <= py <= (y2 + pad_y)

    confident = int(np.sum(kpts[:, 2] >= CONF_DRAW))
    if confident >= 4:
        for a, b in BONES:
            if _on_body(a) and _on_body(b) and dist(kpts[a], kpts[b]) <= 0.62 * longest:
                cv2.line(image, _pt(kpts[a], width, height), _pt(kpts[b], width, height), color, thick, cv2.LINE_AA)
        if _on_body(L_SHOULDER) and _on_body(R_SHOULDER):
            neck = midpoint(kpts[L_SHOULDER], kpts[R_SHOULDER])
            if _on_body(L_HIP) and _on_body(R_HIP):
                pelvis = midpoint(kpts[L_HIP], kpts[R_HIP])
                if dist(neck, pelvis) <= 0.72 * longest:
                    cv2.line(image, _pt(neck, width, height), _pt(pelvis, width, height), color, thick, cv2.LINE_AA)
            if _on_body(NOSE) and dist(neck, kpts[NOSE]) <= 0.45 * longest:
                cv2.line(image, _pt(neck, width, height), _pt(kpts[NOSE], width, height), color, thick, cv2.LINE_AA)
        for index in range(17):
            if index in (L_EYE, R_EYE):
                continue
            if _on_body(index):
                center = _pt(kpts[index], width, height)
                cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
                cv2.circle(image, center, radius, (255, 255, 255), 1, cv2.LINE_AA)

    _draw_eyes(image, kpts, color, box_span)

    label = f"Pose {fighter['slot']}: {fighter['pose']}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.50
    (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, 1)
    text_x = int(np.clip(x1, 4, max(4, width - text_w - 4)))
    text_y = y1 - 8
    if text_y < text_h + 10:
        text_y = min(height - 8, y1 + text_h + 10)
    cv2.rectangle(
        image,
        (text_x - 4, text_y - text_h - 4),
        (text_x + text_w + 4, text_y + baseline + 3),
        (0, 0, 0),
        -1,
        cv2.LINE_AA,
    )
    _text(image, label, (text_x, text_y), scale, color, 1)

    if marker is not None:
        mx, my = _pt(marker, width, height)
        side = max(12, radius * 3)
        cv2.rectangle(image, (mx - side, my - side), (mx + side, my + side), STRIKE_YELLOW, 2, cv2.LINE_AA)


def draw_banner(image, text: str) -> None:
    if not text:
        return
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.62, 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thick)
    x = max(8, (width - text_w) // 2)
    y = 22 + text_h
    pad_x, pad_y = 14, 8
    cv2.rectangle(
        image,
        (x - pad_x, y - text_h - pad_y),
        (x + text_w + pad_x, y + baseline + pad_y),
        (0, 0, 0),
        -1,
        cv2.LINE_AA,
    )
    cv2.rectangle(
        image,
        (x - pad_x, y - text_h - pad_y),
        (x + text_w + pad_x, y + baseline + pad_y),
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(image, text, (x, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def draw_hud(image, fighters: list[dict], clock: str, names: dict[int, str]) -> None:
    height, width = image.shape[:2]
    bar = 42
    overlay = image.copy()
    cv2.rectangle(overlay, (0, height - bar), (width, height), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.84, image, 0.16, 0, image)

    font = cv2.FONT_HERSHEY_SIMPLEX
    by_slot = {fighter["slot"]: fighter for fighter in fighters}

    def side(slot: int, anchor: str) -> None:
        fighter = by_slot.get(slot)
        if fighter is None:
            return
        name = names.get(slot) or f"POSE {slot}"
        text = f"{name}  {fighter['pose']}"
        color = SLOT_COLORS.get(slot, (255, 255, 255))
        (text_w, text_h), _ = cv2.getTextSize(text, font, 0.48, 1)
        if anchor == "left":
            x = 14
        else:
            x = width - text_w - 14
        y = height - 16
        cv2.rectangle(image, (x - 8, y - text_h - 6), (x + text_w + 8, y + 6), color, 1, cv2.LINE_AA)
        _text(image, text, (x, y), 0.48, color, 1)

    side(1, "left")
    side(2, "right")

    (clock_w, _), _ = cv2.getTextSize(clock, font, 0.55, 1)
    _text(image, clock, ((width - clock_w) // 2, height - 15), 0.55, (255, 255, 255), 1)


def render(image, fighters: list[dict], banner: str, clock: str, names: dict[int, str], markers: dict) -> np.ndarray:
    canvas = image.copy()
    ordered = sorted(fighters, key=lambda fighter: float(fighter["box"][2] - fighter["box"][0]) * float(fighter["box"][3] - fighter["box"][1]), reverse=True)
    for fighter in ordered:
        draw_fighter(canvas, fighter, markers.get(fighter["slot"]))
    draw_banner(canvas, banner)
    draw_hud(canvas, fighters, clock, names)
    return canvas
