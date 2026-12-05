"""Tell a red player, a white player, a referee, and the ball apart by color."""

from __future__ import annotations

from collections import Counter, deque

import cv2
import numpy as np

# Fixed colors. The white team is drawn in blue so the box stays visible on a white jersey.
ROLE_COLOR = {
    "RED": (36, 36, 230),
    "WHITE": (230, 90, 20),
    "REFEREE": (0, 220, 255),
    "BALL": (30, 145, 255),
}
ROLE_LABEL = {
    "RED": "RED",
    "WHITE": "WHITE",
    "REFEREE": "REFEREE",
    "BALL": "BALL",
}

PERSON = 0
BALL = 32


def _crop(frame: np.ndarray, box, y0: float, y1: float, x0: float = 0.28, x1_frac: float = 0.72) -> np.ndarray | None:
    height, width = frame.shape[:2]
    x1, top, x2, bottom = [float(v) for v in box]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, bottom - top)
    left = int(np.clip(x1 + x0 * box_w, 0, width - 1))
    right = int(np.clip(x1 + x1_frac * box_w, left + 1, width))
    row0 = int(np.clip(top + y0 * box_h, 0, height - 1))
    row1 = int(np.clip(top + y1 * box_h, row0 + 1, height))
    patch = frame[row0:row1, left:right]
    if patch.size == 0:
        return None
    return patch


def _stats(patch: np.ndarray) -> dict[str, float]:
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Broadcast red sits at a low hue with only moderate saturation. A white number is paler.
    red = ((hue <= 16) | (hue >= 165)) & (sat >= 35) & (val >= 35)
    white = (sat <= 35) & (val >= 175)
    dark = val <= 70
    grey = (sat <= 50) & (val > 70) & (val < 160)
    return {
        "red": float(red.mean()),
        "white": float(white.mean()),
        "dark": float(dark.mean()),
        "grey": float(grey.mean()),
        "sat": float(sat.mean()),
        "val": float(val.mean()),
    }


def _striped(patch: np.ndarray) -> bool:
    """A zebra shirt flips between black and white several times across the chest."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (28, 20), interpolation=cv2.INTER_AREA)
    striped_rows = 0
    for row in small:
        state = 0
        changes = 0
        for value in row:
            current = 1 if value >= 165 else (-1 if value <= 85 else 0)
            if current == 0:
                continue
            if state != 0 and current != state:
                changes += 1
            state = current
        if changes >= 2:
            striped_rows += 1
    return striped_rows >= 6


def classify_jersey(frame: np.ndarray, box) -> str:
    """RED, WHITE, or REFEREE from the torso and the shorts."""
    jersey = _crop(frame, box, 0.16, 0.46)
    shorts = _crop(frame, box, 0.50, 0.72)
    if jersey is None:
        return "WHITE"
    stripes = _crop(frame, box, 0.16, 0.46, 0.05, 0.95)
    torso = _stats(jersey)
    legs = _stats(shorts) if shorts is not None else torso
    red, white = torso["red"], torso["white"]
    # Officials wear black pants. A yellow collar can add a little red; the pants stay black.
    if legs["dark"] >= 0.48 and legs["white"] < 0.10 and red < 0.38:
        return "REFEREE"
    # A dark shirt counts as the official only when the pants are dark too.
    # A white jersey in shade is grey on the chest and light on the legs.
    if (
        torso["val"] < 115
        and white < 0.12
        and red < 0.25
        and (torso["dark"] + torso["grey"]) >= 0.45
        and legs["dark"] >= 0.28
    ):
        return "REFEREE"
    # A zebra shirt is mixed black and white. A white jersey with a dark number is mostly white.
    if (
        stripes is not None
        and _striped(stripes)
        and red < 0.10
        and 0.20 <= white <= 0.65
        and torso["dark"] >= 0.20
    ):
        return "REFEREE"
    # White shorts settle a white jersey even when a red wall or a red number fills the chest.
    if legs["white"] >= 0.18 and legs["red"] < 0.62 and red < 0.75:
        return "WHITE"
    # A bright, low-saturation chest with only some red is the number, not the jersey.
    if red < 0.48 and torso["val"] >= 145 and torso["sat"] < 90 and (white >= 0.06 or torso["sat"] < 65):
        return "WHITE"
    # A red jersey stays saturated. Red trim or a red number on white does not.
    if red >= 0.42 and red > white:
        return "RED"
    if red < 0.42 and torso["sat"] < 130 and torso["val"] >= 110 and legs["dark"] < 0.40:
        return "WHITE"
    if white >= 0.22 and torso["val"] >= 150 and red < 0.48:
        return "WHITE"
    if torso["sat"] < 55 and red < 0.15 and white < 0.25 and legs["dark"] >= 0.28:
        return "REFEREE"
    return "RED" if red > white and red >= 0.42 else "WHITE"


def find_ball(frame: np.ndarray):
    """Orange, roughly round blob on the court. Used when the detector misses the ball."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = ((hue >= 5) & (hue <= 22) & (sat >= 115) & (val >= 90)).astype(np.uint8) * 255
    mask[: int(0.48 * height)] = 0
    mask[int(0.90 * height) :] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_score = 0.0
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < 120.0 or area > 2200.0:
            continue
        peri = float(cv2.arcLength(contour, True))
        if peri < 1.0:
            continue
        circular = 4.0 * 3.1416 * area / (peri * peri)
        if circular < 0.35:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 12 or h < 12 or not (0.65 <= (w / float(h)) <= 1.55):
            continue
        score = circular * min(area, 1800.0)
        if score > best_score:
            best_score = score
            best = np.array([x, y, x + w, y + h], dtype=np.float32)
    return best


def looks_like_ball(frame: np.ndarray, box) -> bool:
    """The game ball is orange. A clock or a logo in the same class is not."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    full = frame[y1:y2, x1:x2]
    if full.size == 0:
        return False
    hsv = cv2.cvtColor(full, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    orange = (hue >= 4) & (hue <= 28) & (sat >= 80) & (val >= 70)
    return float(orange.mean()) >= 0.22


def on_court(box, frame_wh: tuple[int, int]) -> bool:
    """Keep players and referees on the floor. Drop the stands and the scoreboard."""
    frame_w, frame_h = frame_wh
    x1, y1, x2, y2 = [float(v) for v in box]
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    if box_h < 0.10 * frame_h or box_w < 0.025 * frame_w:
        return False
    # Feet have to reach the floor. The bench and the stands end above that line.
    if y2 < 0.42 * frame_h:
        return False
    if y1 > 0.80 * frame_h:
        return False
    center_y = (y1 + y2) * 0.5
    if center_y < 0.24 * frame_h and box_h < 0.12 * frame_h:
        return False
    if center_y > 0.90 * frame_h:
        return False
    return True


class RoleMemory:
    """Hold a track on one role so a red number on a white jersey does not flip the color."""

    def __init__(self, length: int = 8):
        self.length = length
        self.votes: dict[int, deque] = {}

    def role(self, track_id: int, raw: str) -> str:
        history = self.votes.setdefault(track_id, deque(maxlen=self.length))
        history.append(raw)
        return Counter(history).most_common(1)[0][0]
