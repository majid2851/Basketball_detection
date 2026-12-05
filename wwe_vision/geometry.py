"""Small geometry helpers shared by selection, pose rules, and drawing."""

from __future__ import annotations

import numpy as np

NOSE = 0
L_EYE, R_EYE, L_EAR, R_EAR = 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

ARMS = (
    (L_SHOULDER, L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW, R_WRIST),
)
LEGS = (
    (L_HIP, L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE, R_ANKLE),
)

# Bones drawn like a broadcast pose overlay. The neck is added separately.
BONES = (
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW),
    (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW),
    (R_ELBOW, R_WRIST),
    (L_HIP, R_HIP),
    (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP),
    (L_HIP, L_KNEE),
    (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE),
    (R_KNEE, R_ANKLE),
    (NOSE, L_EYE),
    (NOSE, R_EYE),
    (L_EYE, L_EAR),
    (R_EYE, R_EAR),
)

CONF_USE = 0.40
CONF_DRAW = 0.35
CONF_FACE = 0.22


def dist(a, b) -> float:
    return float(np.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def midpoint(a, b) -> np.ndarray:
    return (np.asarray(a, dtype=np.float32)[:2] + np.asarray(b, dtype=np.float32)[:2]) * 0.5


def angle_at(a, b, c) -> float:
    """Interior angle at point b, in degrees."""
    ba = np.asarray(a, dtype=np.float32)[:2] - np.asarray(b, dtype=np.float32)[:2]
    bc = np.asarray(c, dtype=np.float32)[:2] - np.asarray(b, dtype=np.float32)[:2]
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
    cos = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def point_in_box(point, box, pad: float = 0.0) -> bool:
    x, y = float(point[0]), float(point[1])
    x1, y1, x2, y2 = [float(v) for v in box]
    return (x1 - pad) <= x <= (x2 + pad) and (y1 - pad) <= y <= (y2 + pad)


def kp_ok(kpts: np.ndarray, index: int, thr: float = CONF_USE) -> bool:
    return float(kpts[index, 2]) >= thr


def body_scale(kpts: np.ndarray, box) -> float:
    """A body-sized length in pixels, used to make speed thresholds resolution-proof."""
    x1, y1, x2, y2 = [float(v) for v in box]
    height = max(1.0, y2 - y1)
    width = max(1.0, x2 - x1)
    candidates = [0.22 * height, 0.18 * max(height, width)]
    if kp_ok(kpts, L_SHOULDER) and kp_ok(kpts, R_SHOULDER):
        candidates.append(dist(kpts[L_SHOULDER], kpts[R_SHOULDER]) * 1.55)
    if all(kp_ok(kpts, i) for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)):
        shoulder = midpoint(kpts[L_SHOULDER], kpts[R_SHOULDER])
        hip = midpoint(kpts[L_HIP], kpts[R_HIP])
        candidates.append(dist(shoulder, hip))
    return float(max(candidates))


def torso_angle(kpts: np.ndarray) -> float | None:
    """0 means upright, 90 means flat on the mat. None when the torso is not visible."""
    needed = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
    if not all(kp_ok(kpts, i) for i in needed):
        return None
    shoulder = midpoint(kpts[L_SHOULDER], kpts[R_SHOULDER])
    hip = midpoint(kpts[L_HIP], kpts[R_HIP])
    vector = hip - shoulder
    return float(np.degrees(np.arctan2(abs(float(vector[0])), float(vector[1]) + 1e-6)))


def complete_eyes(kpts: np.ndarray, box=None) -> np.ndarray:
    """Make both eyes drawable.

    A turned head often keeps only one eye. That eye is mirrored through the
    nose. If neither eye landed on the face, a pair is placed just above the
    nose so the face still has two visible eyes.
    """
    out = np.asarray(kpts, dtype=np.float32).copy()
    if box is None:
        near = 70.0
    else:
        x1, y1, x2, y2 = [float(v) for v in box]
        near = max(14.0, 0.22 * max(x2 - x1, y2 - y1))

    def _near_nose(index: int) -> bool:
        return (
            kp_ok(out, NOSE, CONF_FACE)
            and kp_ok(out, index, CONF_FACE)
            and dist(out[index], out[NOSE]) <= near
        )

    left, right = _near_nose(L_EYE), _near_nose(R_EYE)
    if not left:
        out[L_EYE, 2] = 0.0
    if not right:
        out[R_EYE, 2] = 0.0
    if left and right:
        return out
    if not kp_ok(out, NOSE, CONF_FACE):
        return out
    if left or right:
        known = L_EYE if left else R_EYE
        missing = R_EYE if left else L_EYE
        out[missing, :2] = 2.0 * out[NOSE, :2] - out[known, :2]
        out[missing, 2] = max(float(out[known, 2]), CONF_FACE)
        return out
    if not all(kp_ok(out, index) for index in (L_SHOULDER, R_SHOULDER)):
        return out
    neck = midpoint(out[L_SHOULDER], out[R_SHOULDER])
    down = neck - out[NOSE, :2]
    length = float(np.linalg.norm(down))
    if length < 4.0:
        return out
    up = -down / length
    side = np.array([-up[1], up[0]], dtype=np.float32)
    span = max(8.0, 0.16 * dist(out[L_SHOULDER], out[R_SHOULDER]))
    out[L_EYE, :2] = out[NOSE, :2] + up * span * 0.9 + side * span
    out[R_EYE, :2] = out[NOSE, :2] + up * span * 0.9 - side * span
    out[L_EYE, 2] = CONF_FACE
    out[R_EYE, 2] = CONF_FACE
    return out


def trim_limbs(kpts: np.ndarray, box) -> np.ndarray:
    """Drop a joint that cannot belong to this body.

    A detector sometimes pins a wrist or an ankle on the other wrestler. The
    bone then stretches across the frame. Real limbs stay inside the box.
    """
    out = np.asarray(kpts, dtype=np.float32).copy()
    x1, y1, x2, y2 = [float(v) for v in box]
    longest = max(24.0, x2 - x1, y2 - y1)
    torso = None
    if all(out[index, 2] >= CONF_DRAW for index in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)):
        shoulder = midpoint(out[L_SHOULDER], out[R_SHOULDER])
        hip = midpoint(out[L_HIP], out[R_HIP])
        torso = dist(shoulder, hip)
    # A real thigh is about as long as the torso. A joint stuck on the other man is much longer.
    limit = 1.70 * torso if torso is not None and torso > 12.0 else 0.42 * longest
    chains = (
        (L_SHOULDER, L_ELBOW, L_WRIST),
        (R_SHOULDER, R_ELBOW, R_WRIST),
        (L_HIP, L_KNEE, L_ANKLE),
        (R_HIP, R_KNEE, R_ANKLE),
    )
    for chain in chains:
        for parent, child in zip(chain, chain[1:]):
            if out[parent, 2] < CONF_DRAW or out[child, 2] < CONF_DRAW:
                out[child, 2] = 0.0
                continue
            length = dist(out[parent], out[child])
            if length < 3.0 or length > limit:
                out[child, 2] = 0.0
    return out


def box_center(box) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in box]
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
