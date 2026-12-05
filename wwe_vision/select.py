"""Keep the two fighters and ignore the crowd, referee, and duplicate boxes."""

from __future__ import annotations

import numpy as np

from wwe_vision.geometry import CONF_DRAW, CONF_FACE, box_iou, dist

MIN_AREA_FRACTION = 0.012
MIN_OF_LARGEST = 0.20
DUP_IOU = 0.72
FORGET_AFTER = 15

# Left/right chains. A swapped chain makes the skeleton twist even when the body did not.
ARM_PAIRS = ((5, 6), (7, 8), (9, 10))
LEG_PAIRS = ((11, 12), (13, 14), (15, 16))
FACE_PAIRS = ((1, 2), (3, 4))


def _area(box) -> float:
    x1, y1, x2, y2 = [float(v) for v in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def filter_people(dets: list[dict], frame_wh: tuple[int, int]) -> list[dict]:
    """Drop spectators and doubled boxes. Wrestlers dominate the frame."""
    frame_w, frame_h = frame_wh
    frame_area = float(frame_w * frame_h)
    kept = []
    for det in dets:
        box = det["box"]
        x1, y1, x2, y2 = [float(v) for v in box]
        width, height = x2 - x1, y2 - y1
        area = width * height
        if area < MIN_AREA_FRACTION * frame_area:
            continue
        if height < 0.10 * frame_h and width < 0.22 * frame_w:
            continue
        center_y = (y1 + y2) * 0.5
        if center_y < 0.20 * frame_h and area < 0.08 * frame_area:
            continue
        item = dict(det)
        item["area"] = area
        kept.append(item)
    if not kept:
        return []

    largest = max(item["area"] for item in kept)
    kept = [item for item in kept if item["area"] >= MIN_OF_LARGEST * largest]
    kept.sort(key=lambda item: item["area"], reverse=True)

    unique = []
    for item in kept:
        if all(box_iou(item["box"], other["box"]) < DUP_IOU for other in unique):
            unique.append(item)
    return unique


class SlotBank:
    """Lock Pose 1 and Pose 2 onto the same bodies across frames.

    The first time both slots are empty, the left fighter becomes Pose 1
    and the right fighter becomes Pose 2, matching the reference overlay.
    """

    def __init__(self, slots: int = 2, forget_after: int = FORGET_AFTER):
        self.slots = slots
        self.forget_after = forget_after
        self.track_ids: list[int | None] = [None] * slots
        self.boxes: list[np.ndarray | None] = [None] * slots
        self.missing = [0] * slots

    def update(self, dets: list[dict]) -> list[tuple[int, dict, bool]]:
        """Return (slot number starting at 1, detection, continued).

        continued is false when a slot is given to a new body, so the smoother
        and strike history can reset instead of blending two people together.
        """
        chosen: dict[int, tuple[dict, bool]] = {}
        used: set[int] = set()

        for slot in range(self.slots):
            if self.track_ids[slot] is None:
                continue
            match = self._match(slot, dets, used)
            if match is None:
                self.missing[slot] += 1
                if self.missing[slot] > self.forget_after:
                    self.track_ids[slot] = None
                    self.boxes[slot] = None
                continue
            used.add(match)
            # A camera cut keeps the tracker id but drops the body in a new place.
            # Treat that as a new body so the skeleton does not stretch across the cut.
            continued = True
            if self.boxes[slot] is not None and box_iou(self.boxes[slot], dets[match]["box"]) < 0.12:
                continued = False
            self._adopt(slot, dets[match])
            chosen[slot] = (dets[match], continued)

        rest = [index for index in range(len(dets)) if index not in used]
        empty = [slot for slot in range(self.slots) if slot not in chosen and self.track_ids[slot] is None]
        if len(empty) >= 2 and len(rest) >= 2:
            # Two largest bodies, then left to right so Pose 1 is the left fighter.
            biggest = sorted(rest, key=lambda index: dets[index]["area"], reverse=True)[: len(empty)]
            rest = sorted(biggest, key=lambda index: float(dets[index]["box"][0] + dets[index]["box"][2]))
        else:
            rest.sort(key=lambda index: dets[index]["area"], reverse=True)
        for slot, index in zip(empty, rest):
            self._adopt(slot, dets[index])
            chosen[slot] = (dets[index], False)

        return [(slot + 1, chosen[slot][0], chosen[slot][1]) for slot in range(self.slots) if slot in chosen]

    def _match(self, slot: int, dets: list[dict], used: set[int]) -> int | None:
        """Prefer the body that stayed put over a tracker id that swapped during a clinch."""
        track_id = self.track_ids[slot]
        best = None
        best_score = 0.85
        for index, det in enumerate(dets):
            if index in used:
                continue
            overlap = 0.0 if self.boxes[slot] is None else box_iou(self.boxes[slot], det["box"])
            same_id = track_id is not None and det["id"] == track_id
            if same_id and self.boxes[slot] is None:
                return index
            score = overlap * 3.0
            if same_id and overlap >= 0.12:
                score += 2.0
            elif same_id:
                score += 0.4
            if score > best_score:
                best_score = score
                best = index
        return best

    def _adopt(self, slot: int, det: dict) -> None:
        self.track_ids[slot] = int(det["id"])
        self.boxes[slot] = np.asarray(det["box"], dtype=np.float32)
        self.missing[slot] = 0


def _min_conf(index: int) -> float:
    return CONF_FACE if index <= 4 else CONF_DRAW


def _chain_cost(current: np.ndarray, previous: np.ndarray, pairs, swap: bool) -> tuple[float, int]:
    total = 0.0
    count = 0
    for left, right in pairs:
        src_left, src_right = (right, left) if swap else (left, right)
        for src, dst in ((src_left, left), (src_right, right)):
            if current[src, 2] < _min_conf(src) or previous[dst, 2] < _min_conf(dst):
                continue
            total += dist(current[src], previous[dst])
            count += 1
    return total, count


def _maybe_swap(current: np.ndarray, previous: np.ndarray, pairs) -> None:
    keep, keep_n = _chain_cost(current, previous, pairs, swap=False)
    swapped, swap_n = _chain_cost(current, previous, pairs, swap=True)
    if swap_n >= 2 and keep_n >= 2 and swapped + 6.0 < keep:
        for left, right in pairs:
            current[[left, right]] = current[[right, left]]


class KeypointSmoother:
    """Follow the body without copying keypoint flicker.

    Slow joints are smoothed hard. A fast punch is passed through. A joint that
    jumps on its own, or a left/right swap, is ignored so the skeleton stays on
    the limb it was already drawing.
    """

    def __init__(self, hold_frames: int = 4):
        self.hold_frames = hold_frames
        self.prev: dict[int, np.ndarray] = {}
        self.holds: dict[int, np.ndarray] = {}

    def reset(self, slot: int) -> None:
        self.prev.pop(slot, None)
        self.holds.pop(slot, None)

    def apply(self, slot: int, kpts: np.ndarray, box=None) -> tuple[np.ndarray, np.ndarray]:
        current = np.asarray(kpts, dtype=np.float32).copy()
        fresh = np.zeros(17, dtype=bool)
        previous = self.prev.get(slot)
        holds = self.holds.get(slot)
        if holds is None:
            holds = np.zeros(17, dtype=np.int32)
        for index in range(17):
            if current[index, 2] < _min_conf(index):
                current[index, 2] = 0.0
        if previous is not None:
            _maybe_swap(current, previous, ARM_PAIRS)
            _maybe_swap(current, previous, LEG_PAIRS)
            _maybe_swap(current, previous, FACE_PAIRS)
        if previous is None:
            fresh[:] = np.array([current[index, 2] >= _min_conf(index) for index in range(17)])
            self.prev[slot] = current.copy()
            self.holds[slot] = holds
            return current, fresh

        scale = _body_pixels(box)
        shifts = [
            dist(current[index], previous[index])
            for index in range(17)
            if current[index, 2] >= _min_conf(index) and previous[index, 2] >= _min_conf(index)
        ]
        typical = float(np.median(shifts)) if shifts else 0.0

        output = current.copy()
        for index in range(17):
            seen = current[index, 2] >= _min_conf(index)
            held = previous[index, 2] >= _min_conf(index)
            if seen and held:
                speed = dist(current[index], previous[index])
                # Eyes stay with the face. A leaping wrist or ankle is the glitch we drop.
                if index > 4 and speed > typical + 0.35 * scale and speed > 0.45 * scale:
                    output[index, :2] = previous[index, :2]
                    output[index, 2] = CONF_DRAW
                    holds[index] += 1
                    if holds[index] <= self.hold_frames:
                        continue
                alpha = _follow_alpha(speed, scale)
                output[index, :2] = alpha * current[index, :2] + (1.0 - alpha) * previous[index, :2]
                output[index, 2] = current[index, 2]
                fresh[index] = True
                holds[index] = 0
            elif seen:
                fresh[index] = True
                holds[index] = 0
            elif held and holds[index] < self.hold_frames:
                output[index, :2] = previous[index, :2]
                output[index, 2] = max(float(previous[index, 2]), _min_conf(index))
                holds[index] += 1
            else:
                output[index, 2] = 0.0
        self.prev[slot] = output.copy()
        self.holds[slot] = holds
        return output, fresh


def _body_pixels(box) -> float:
    if box is None:
        return 80.0
    x1, y1, x2, y2 = [float(v) for v in box]
    return max(24.0, 0.22 * max(x2 - x1, y2 - y1))


def _follow_alpha(speed: float, scale: float) -> float:
    """Slow motion stays smooth. A fast limb is allowed to catch up."""
    brisk = speed / max(scale * 0.08, 1.0)
    return float(np.clip(0.28 + 0.57 * min(brisk, 1.0), 0.28, 0.85))
