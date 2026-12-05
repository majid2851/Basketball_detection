"""Pose labels and punch/kick reading from YOLO body keypoints.

Labels follow the broadcast overlay in the reference clip: STRIKING, DEFENSE,
plus wrestling states the clip actually contains (GRAPPLING, GROUNDED, KNEELING).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from wwe_vision.geometry import (
    ARMS,
    LEGS,
    L_HIP,
    L_SHOULDER,
    NOSE,
    R_EYE,
    R_HIP,
    R_SHOULDER,
    L_EAR,
    L_EYE,
    R_EAR,
    angle_at,
    body_scale,
    box_center,
    box_iou,
    dist,
    kp_ok,
    midpoint,
    point_in_box,
    torso_angle,
)

GROUNDED_HARD = 78.0
GROUNDED_SOFT = 64.0
KNEE_BENT_MAX = 115.0
PUNCH_SPEED = 0.140
KICK_SPEED = 0.155
AIM_COS = 0.20
KICK_AIM_COS = 0.35

POSE_NAMES = (
    "STRIKING",
    "DEFENSE",
    "GRAPPLING",
    "LIFTING",
    "LIFTED",
    "GROUNDED",
    "KNEELING",
    "STANDING",
    "CLOSE-UP",
)


def _head_point(kpts: np.ndarray) -> np.ndarray | None:
    if kp_ok(kpts, NOSE):
        return kpts[NOSE, :2]
    if kp_ok(kpts, L_EYE) and kp_ok(kpts, R_EYE):
        return midpoint(kpts[L_EYE], kpts[R_EYE])
    return None


def _hands_guarding(kpts: np.ndarray, scale: float) -> bool:
    head = _head_point(kpts)
    if head is None:
        return False
    raised = 0
    tight = 0
    for shoulder, _elbow, wrist in ARMS:
        if not (kp_ok(kpts, shoulder) and kp_ok(kpts, wrist)):
            continue
        if kpts[wrist, 1] <= kpts[shoulder, 1] + 0.12 * scale and dist(kpts[wrist], head) < 1.05 * scale:
            raised += 1
            if dist(kpts[wrist], head) < 0.62 * scale:
                tight += 1
    return raised >= 2 or tight >= 1


def _kneeling(kpts: np.ndarray, scale: float, torso: float | None) -> bool:
    if torso is not None and torso >= 60.0:
        return False
    for hip, knee, ankle in LEGS:
        if not all(kp_ok(kpts, i) for i in (hip, knee, ankle)):
            continue
        bend = angle_at(kpts[hip], kpts[knee], kpts[ankle])
        ankle_drop = float(kpts[ankle, 1] - kpts[knee, 1])
        if bend < KNEE_BENT_MAX and ankle_drop < 0.60 * scale:
            return True
    return False


def _wrist_contact(kpts: np.ndarray, opponent_box, opponent_kpts, scale: float) -> bool:
    targets = []
    if opponent_kpts is not None:
        for index in (NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP):
            if kp_ok(opponent_kpts, index):
                targets.append(opponent_kpts[index, :2])
    for _shoulder, _elbow, wrist in ARMS:
        if not kp_ok(kpts, wrist):
            continue
        if opponent_box is not None and point_in_box(kpts[wrist], opponent_box):
            return True
        if any(dist(kpts[wrist], target) < 0.75 * scale for target in targets):
            return True
    return False


def _has_head(kpts: np.ndarray | None) -> bool:
    if kpts is None:
        return False
    return any(kp_ok(kpts, index) for index in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR))


def _stack_role(box, kpts, opponent_box, opponent_kpts) -> str | None:
    """LIFTING is the base of a vertical stack. LIFTED is the body carried on top.

    Both boxes need a head. A clinch that the detector split into a torso and a pair
    of legs fails that test and is not called a lift.
    """
    if kpts is not None and not _has_head(kpts):
        return None
    if opponent_kpts is not None and not _has_head(opponent_kpts):
        return None
    if opponent_box is None:
        return None
    ax1, ay1, ax2, ay2 = [float(v) for v in box]
    bx1, by1, bx2, by2 = [float(v) for v in opponent_box]
    width_a, height_a = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    width_b, height_b = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
    overlap_x = min(ax2, bx2) - max(ax1, bx1)
    if overlap_x < 0.35 * min(width_a, width_b):
        return None
    # A clinch overlaps down the torso. A lift only meets at the shoulders.
    overlap_y = min(ay2, by2) - max(ay1, by1)
    if overlap_y > 0.35 * min(height_a, height_b):
        return None
    center_a = (ay1 + ay2) * 0.5
    center_b = (by1 + by2) * 0.5
    if center_b < ay1 + 0.30 * height_a and by2 < ay1 + 0.55 * height_a:
        return "LIFTING"
    if center_a < by1 + 0.30 * height_b and ay2 < by1 + 0.55 * height_b:
        return "LIFTED"
    return None


def _grappling(kpts: np.ndarray, box, opponent_box, opponent_kpts, scale: float) -> bool:
    if opponent_box is None:
        return False
    overlap = box_iou(box, opponent_box)
    centers = dist(box_center(box), box_center(opponent_box))
    near = overlap >= 0.05 or centers < 1.35 * max(scale, 1.0)
    if not near and overlap < 0.18:
        return False
    if _wrist_contact(kpts, opponent_box, opponent_kpts, scale):
        return True
    return overlap >= 0.22


def _bodies_locked(box, opponent_box) -> bool:
    """True when the two boxes are on top of each other, as in a clinch."""
    if opponent_box is None:
        return False
    ax1, ay1, ax2, ay2 = [float(v) for v in box]
    bx1, by1, bx2, by2 = [float(v) for v in opponent_box]
    width_a = max(1.0, ax2 - ax1)
    height_a = max(1.0, ay2 - ay1)
    width_b = max(1.0, bx2 - bx1)
    height_b = max(1.0, by2 - by1)
    overlap_x = min(ax2, bx2) - max(ax1, bx1)
    if overlap_x < 0.40 * min(width_a, width_b):
        return False
    gap = max(ay1, by1) - min(ay2, by2)
    return gap <= 0.12 * min(height_a, height_b)


def _close_up(kpts: np.ndarray, box, frame_wh: tuple[int, int]) -> bool:
    frame_w, frame_h = frame_wh
    x1, y1, x2, y2 = [float(v) for v in box]
    area_ratio = ((x2 - x1) * (y2 - y1)) / float(frame_w * frame_h)
    hips = kp_ok(kpts, L_HIP) or kp_ok(kpts, R_HIP)
    shoulders = kp_ok(kpts, L_SHOULDER) or kp_ok(kpts, R_SHOULDER)
    if area_ratio > 0.38 and not hips:
        return True
    if area_ratio > 0.22 and not shoulders:
        return True
    return False


def classify_pose(
    kpts: np.ndarray,
    box,
    frame_wh: tuple[int, int],
    opponent_box,
    opponent_kpts,
    striking: bool,
) -> str:
    """Pick one broadcast label for this fighter on this frame."""
    if _close_up(kpts, box, frame_wh):
        return "CLOSE-UP"

    scale = body_scale(kpts, box)
    torso = torso_angle(kpts)
    # A body across the shoulders is a lift, even when the carried torso is horizontal.
    stacked = _stack_role(box, kpts, opponent_box, opponent_kpts)
    if stacked:
        return stacked

    if torso is not None and torso >= GROUNDED_HARD:
        return "GROUNDED"
    box_w = float(box[2] - box[0])
    box_h = max(1.0, float(box[3] - box[1]))
    # Flat on the canvas: the box is wide. A leaning clinch is tall, so it does not qualify.
    if box_w > box_h * 1.55 and (torso is None or torso >= 48.0):
        return "GROUNDED"
    # A counted punch or kick wins over a loose overlap. A deep clinch stays a hold.
    clinch = _bodies_locked(box, opponent_box) or _grappling(kpts, box, opponent_box, opponent_kpts, scale)
    overlap = box_iou(box, opponent_box) if opponent_box is not None else 0.0
    if striking and overlap < 0.28:
        return "STRIKING"
    if clinch:
        return "GRAPPLING"
    if striking:
        return "STRIKING"
    if torso is not None and torso >= GROUNDED_SOFT:
        return "GROUNDED"
    if _hands_guarding(kpts, scale):
        return "DEFENSE"
    if _kneeling(kpts, scale, torso):
        return "KNEELING"
    return "STANDING"


class _Limb:
    def __init__(self):
        self.history: deque = deque(maxlen=5)
        self.in_peak = False
        self.peak_frame = 0
        self.start_frame = 0
        self.start_rel = None
        self.start_xy = None
        self.start_inside = False
        self.max_speed = 0.0
        self.peak_xy = None
        self.aimed = False
        self.extending = False
        self.straight = False


class _OpenStrike:
    def __init__(self, slot: int, kind: str, joint: int, expire: int, entered: bool, serial: int):
        self.slot = slot
        self.kind = kind
        self.joint = joint
        self.expire = expire
        self.entered = entered
        self.serial = serial
        self.resolved = False
        self.saw_opponent = False


class StrikeTracker:
    """Turns wrist and ankle speed peaks into punch and kick events.

    A strike only counts when the limb starts outside the opponent and moves
    toward them. Grappling hands that are already on the other fighter are ignored.
    """

    def __init__(self, fps: float):
        self.fps = fps if fps > 1 else 30.0
        self.limbs: dict[tuple[int, int], _Limb] = {}
        self.open: list[_OpenStrike] = []
        self.events: list[dict] = []
        self.flash_until: dict[int, int] = {}
        self.flash_xy: dict[int, tuple[float, float]] = {}
        self.last_launch: dict[int, int] = {}
        self.combo_count = 0
        self.combo_slot = None
        self.combo_kind = None
        self.combo_results: list[str] = []
        self.combo_serial = 0
        self.combo_last_frame = -10_000
        self.banner_text = ""
        self.banner_until = -1
        self.combo_gap = int(round(0.90 * self.fps))
        self.banner_hold = int(round(1.25 * self.fps))
        self.window = 8

    def reset_slot(self, slot: int) -> None:
        for key in [key for key in self.limbs if key[0] == slot]:
            del self.limbs[key]
        self.open = [item for item in self.open if item.slot != slot]
        self.flash_until.pop(slot, None)
        self.flash_xy.pop(slot, None)

    def _limb(self, slot: int, joint: int) -> _Limb:
        key = (slot, joint)
        limb = self.limbs.get(key)
        if limb is None:
            limb = _Limb()
            self.limbs[key] = limb
        return limb

    def _people_by_slot(self, people: list[dict]) -> dict[int, dict]:
        return {person["slot"]: person for person in people}

    def _opponent(self, person: dict, by_slot: dict[int, dict]) -> dict | None:
        for slot, other in by_slot.items():
            if slot != person["slot"]:
                return other
        return None

    def _sample_limb(self, person, parent: int, mid: int, joint: int, frame_idx: int):
        kpts = person["kpts"]
        fresh = person["fresh"]
        if not (fresh[parent] and fresh[joint] and kp_ok(kpts, parent) and kp_ok(kpts, joint)):
            return None
        if not kp_ok(kpts, mid):
            return None
        rel = kpts[joint, :2] - kpts[parent, :2]
        return {
            "frame": frame_idx,
            "rel": rel.astype(np.float32),
            "xy": kpts[joint, :2].astype(np.float32),
            "straight_arm": dist(kpts[parent], kpts[joint])
            > 0.78 * (dist(kpts[parent], kpts[mid]) + dist(kpts[mid], kpts[joint])),
            "knee_angle": angle_at(kpts[parent], kpts[mid], kpts[joint]) if parent in (L_HIP, R_HIP) else None,
        }

    def _launch(self, slot: int, kind: str, joint: int, frame_idx: int, xy, entered: bool, saw_opponent: bool) -> None:
        if frame_idx - self.last_launch.get(slot, -10_000) < 5:
            return
        self.last_launch[slot] = frame_idx
        if slot == self.combo_slot and frame_idx - self.combo_last_frame <= self.combo_gap:
            self.combo_count += 1
            if kind != self.combo_kind:
                self.combo_kind = "STRIKE"
        else:
            self.combo_count = 1
            self.combo_slot = slot
            self.combo_kind = kind
            self.combo_results = []
            self.combo_serial += 1
        self.combo_last_frame = frame_idx
        strike = _OpenStrike(slot, kind, joint, frame_idx + self.window, entered, self.combo_serial)
        strike.saw_opponent = saw_opponent
        self.open.append(strike)
        self.flash_until[slot] = frame_idx + self.window + 4
        self.flash_xy[slot] = (float(xy[0]), float(xy[1]))
        self._refresh_banner(frame_idx)

    def _refresh_banner(self, frame_idx: int) -> None:
        kind = self.combo_kind or "STRIKE"
        if self.combo_count >= 2:
            label = f"{kind} COMBO x{self.combo_count}"
        else:
            label = f"{kind} x1"
        if self.combo_results and len(self.combo_results) == self.combo_count:
            if all(item == "LANDED" for item in self.combo_results):
                label += " LANDED"
            elif all(item == "MISSED" for item in self.combo_results):
                label += " MISSED"
            else:
                label += " SPLIT"
        self.banner_text = label
        self.banner_until = frame_idx + self.banner_hold

    def _resolve(self, strike: _OpenStrike, frame_idx: int) -> None:
        if strike.resolved:
            return
        strike.resolved = True
        if strike.entered:
            result = "LANDED"
        elif strike.saw_opponent:
            result = "MISSED"
        else:
            result = ""
        same_combo = strike.serial == self.combo_serial and strike.slot == self.combo_slot
        event = {
            "frame": max(0, strike.expire - self.window),
            "time": round(max(0, strike.expire - self.window) / self.fps, 3),
            "slot": strike.slot,
            "kind": strike.kind,
            "result": result or "THROWN",
            "combo": self.combo_count if same_combo else 1,
        }
        self.events.append(event)
        if same_combo and result:
            self.combo_results.append(result)
            self._refresh_banner(frame_idx)

    def _update_open(self, by_slot: dict[int, dict], frame_idx: int) -> None:
        still_open = []
        for strike in self.open:
            person = by_slot.get(strike.slot)
            opponent = None
            if person is not None:
                opponent = self._opponent(person, by_slot)
                xy = person["kpts"][strike.joint, :2]
                self.flash_xy[strike.slot] = (float(xy[0]), float(xy[1]))
                if opponent is not None:
                    strike.saw_opponent = True
                    if point_in_box(xy, opponent["box"], pad=6.0):
                        strike.entered = True
            if frame_idx >= strike.expire:
                self._resolve(strike, frame_idx)
            else:
                still_open.append(strike)
        self.open = still_open

    def _consider_peak(self, person: dict, limb: _Limb, kind: str, joint: int, opponent, frame_idx: int) -> None:
        if limb.start_rel is None or limb.start_xy is None or limb.peak_xy is None:
            return
        if limb.start_inside:
            return
        if opponent is not None and box_iou(person["box"], opponent["box"]) >= 0.12:
            # Hands that are already in a clinch or a lift are not punches.
            return
        if opponent is None:
            if not limb.extending or not limb.straight:
                return
        elif not limb.aimed or not limb.extending:
            return
        travel = dist(limb.start_xy, limb.peak_xy) if limb.start_xy is not None else 0.0
        # A real strike crosses a chunk of the body. A keypoint flicker does not.
        if travel < 0.40 * max(person["scale"], 1.0):
            return
        if kind == "PUNCH" and not limb.straight:
            return
        if kind == "KICK" and not limb.straight:
            return
        entered = False
        if opponent is not None and point_in_box(limb.peak_xy, opponent["box"], pad=6.0):
            entered = True
        self._launch(person["slot"], kind, joint, frame_idx, limb.peak_xy, entered, opponent is not None)

    def _track_limb(self, person, opponent, parent, mid, joint, kind, speed_ratio, aim_cos, frame_idx: int) -> None:
        sample = self._sample_limb(person, parent, mid, joint, frame_idx)
        limb = self._limb(person["slot"], joint)
        if sample is None:
            return
        scale = max(person["scale"], 1.0)
        if limb.history and dist(sample["xy"], limb.history[-1]["xy"]) > 0.50 * scale:
            # Joint swapped identity or the rope hid it. Do not turn that jump into a punch.
            limb.history.clear()
            limb.in_peak = False
            limb.history.append(sample)
            return
        limb.history.append(sample)
        if len(limb.history) < 3:
            return
        older = limb.history[-3]
        newest = limb.history[-1]
        dt = max(1, newest["frame"] - older["frame"])
        speed = dist(newest["rel"], older["rel"]) / dt
        threshold = speed_ratio * scale

        if not limb.in_peak and speed >= threshold:
            limb.in_peak = True
            limb.start_frame = older["frame"]
            limb.start_rel = older["rel"].copy()
            limb.start_xy = older["xy"].copy()
            limb.peak_frame = newest["frame"]
            limb.max_speed = speed
            limb.peak_xy = newest["xy"].copy()
            limb.start_inside = opponent is not None and point_in_box(older["xy"], opponent["box"], pad=0.0)
            limb.aimed = False
            limb.extending = False
            limb.straight = False

        if limb.in_peak:
            if speed >= limb.max_speed:
                limb.max_speed = speed
                limb.peak_xy = newest["xy"].copy()
                limb.peak_frame = newest["frame"]
            delta = newest["rel"] - limb.start_rel
            # Latch these for the whole peak. The frame where speed drops is the
            # arm coming back, and that frame is often bent again.
            if float(np.linalg.norm(newest["rel"])) > float(np.linalg.norm(limb.start_rel)) + 0.03 * scale:
                limb.extending = True
            if newest["straight_arm"] or (newest["knee_angle"] is not None and newest["knee_angle"] >= 145.0):
                limb.straight = True
            if opponent is not None and float(np.linalg.norm(delta)) > 1.0:
                aim = box_center(opponent["box"]) - person["kpts"][parent, :2]
                denom = float(np.linalg.norm(delta) * np.linalg.norm(aim)) + 1e-6
                if float(np.dot(delta, aim) / denom) >= aim_cos:
                    limb.aimed = True

            timed_out = newest["frame"] - limb.start_frame > 10
            cooled = speed < threshold * 0.65 and newest["frame"] > limb.peak_frame
            if timed_out or cooled:
                self._consider_peak(person, limb, kind, joint, opponent, frame_idx)
                limb.in_peak = False

    def update(self, frame_idx: int, people: list[dict]) -> set[int]:
        by_slot = self._people_by_slot(people)
        self._update_open(by_slot, frame_idx)
        active_slots = {person["slot"] for person in people}

        for person in people:
            opponent = self._opponent(person, by_slot)
            for shoulder, elbow, wrist in ARMS:
                self._track_limb(
                    person, opponent, shoulder, elbow, wrist, "PUNCH", PUNCH_SPEED, AIM_COS, frame_idx
                )
            for hip, knee, ankle in LEGS:
                self._track_limb(
                    person, opponent, hip, knee, ankle, "KICK", KICK_SPEED, KICK_AIM_COS, frame_idx
                )

        for slot in list(self.limbs):
            if slot[0] not in active_slots and slot[0] not in {item.slot for item in self.open}:
                pass

        striking = {item.slot for item in self.open}
        for slot, until in self.flash_until.items():
            if frame_idx <= until:
                striking.add(slot)
        return striking

    def marker(self, slot: int, frame_idx: int):
        # The yellow box appears only after a strike is accepted, not on every fast joint.
        if frame_idx <= self.flash_until.get(slot, -1):
            return self.flash_xy.get(slot)
        return None

    def banner(self, frame_idx: int) -> str:
        if frame_idx <= self.banner_until and self.banner_text:
            return self.banner_text
        return ""

    def finish(self, frame_idx: int, people: list[dict]) -> None:
        by_slot = self._people_by_slot(people)
        for person in people:
            opponent = self._opponent(person, by_slot)
            for (_slot, joint), limb in list(self.limbs.items()):
                if _slot != person["slot"] or not limb.in_peak:
                    continue
                kind = "KICK" if joint in (15, 16) else "PUNCH"
                self._consider_peak(person, limb, kind, joint, opponent, frame_idx)
                limb.in_peak = False
        for strike in list(self.open):
            self._resolve(strike, frame_idx)
        self.open = []
