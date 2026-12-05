"""Pose rules and fighter identity, without a GPU."""

from __future__ import annotations

import unittest

import numpy as np

from wwe_vision.geometry import L_ANKLE, L_ELBOW, L_EYE, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, R_EYE, complete_eyes
from wwe_vision.geometry import NOSE, R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST, body_scale
from wwe_vision.pose import StrikeTracker, classify_pose
from wwe_vision.select import KeypointSmoother, SlotBank


def _blank() -> np.ndarray:
    return np.zeros((17, 3), dtype=np.float32)


def _put(kpts, index, x, y, conf=0.95):
    kpts[index] = (x, y, conf)


def _standing(wrist_right=(132, 180)) -> np.ndarray:
    kpts = _blank()
    _put(kpts, NOSE, 100, 40)
    _put(kpts, L_SHOULDER, 80, 80)
    _put(kpts, R_SHOULDER, 120, 80)
    _put(kpts, L_ELBOW, 70, 130)
    _put(kpts, R_ELBOW, 126, 130)
    _put(kpts, L_WRIST, 68, 180)
    _put(kpts, R_WRIST, wrist_right[0], wrist_right[1])
    _put(kpts, L_HIP, 88, 190)
    _put(kpts, R_HIP, 112, 190)
    _put(kpts, L_KNEE, 86, 270)
    _put(kpts, R_KNEE, 114, 270)
    _put(kpts, L_ANKLE, 84, 350)
    _put(kpts, R_ANKLE, 116, 350)
    return kpts


class PoseRuleTests(unittest.TestCase):
    def test_standing(self):
        box = np.array([50, 30, 160, 370], dtype=np.float32)
        label = classify_pose(_standing(), box, (720, 720), None, None, False)
        self.assertEqual(label, "STANDING")

    def test_striking_overrides_stance(self):
        box = np.array([50, 30, 160, 370], dtype=np.float32)
        label = classify_pose(_standing(), box, (720, 720), None, None, True)
        self.assertEqual(label, "STRIKING")

    def test_defense_when_both_hands_cover_the_head(self):
        kpts = _standing()
        _put(kpts, L_WRIST, 92, 48)
        _put(kpts, R_WRIST, 112, 50)
        box = np.array([50, 30, 160, 370], dtype=np.float32)
        label = classify_pose(kpts, box, (720, 720), None, None, False)
        self.assertEqual(label, "DEFENSE")

    def test_grounded_when_the_torso_is_flat(self):
        kpts = _standing()
        _put(kpts, L_SHOULDER, 80, 200)
        _put(kpts, R_SHOULDER, 120, 200)
        _put(kpts, L_HIP, 210, 206)
        _put(kpts, R_HIP, 250, 210)
        box = np.array([60, 160, 280, 280], dtype=np.float32)
        label = classify_pose(kpts, box, (720, 720), None, None, False)
        self.assertEqual(label, "GROUNDED")

    def test_kneeling_when_the_ankle_stays_by_the_knee(self):
        kpts = _standing()
        _put(kpts, L_ANKLE, 140, 278)
        _put(kpts, R_ANKLE, 160, 276)
        box = np.array([50, 30, 180, 320], dtype=np.float32)
        label = classify_pose(kpts, box, (720, 720), None, None, False)
        self.assertEqual(label, "KNEELING")

    def test_grappling_when_a_hand_is_on_the_opponent(self):
        kpts = _standing(wrist_right=(210, 180))
        box = np.array([50, 30, 170, 370], dtype=np.float32)
        opponent = np.array([160, 40, 320, 420], dtype=np.float32)
        label = classify_pose(kpts, box, (720, 720), opponent, None, False)
        self.assertEqual(label, "GRAPPLING")

    def test_a_split_body_is_not_called_a_lift(self):
        legs = _blank()
        _put(legs, L_HIP, 140, 420)
        _put(legs, R_HIP, 190, 424)
        _put(legs, L_KNEE, 138, 520)
        _put(legs, R_KNEE, 192, 518)
        lower = np.array([100, 360, 280, 700], dtype=np.float32)
        upper = np.array([110, 80, 270, 400], dtype=np.float32)
        label = classify_pose(legs, lower, (540, 960), upper, _standing(), False)
        self.assertNotEqual(label, "LIFTING")

    def test_overlapping_boxes_read_as_a_clinch(self):
        box = np.array([80, 80, 260, 520], dtype=np.float32)
        other = np.array([180, 100, 360, 540], dtype=np.float32)
        label = classify_pose(_standing(), box, (540, 960), other, None, False)
        self.assertEqual(label, "GRAPPLING")

    def test_lifting_when_one_body_is_across_the_shoulders(self):
        kpts = _standing()
        base = np.array([100, 200, 280, 700], dtype=np.float32)
        carried = np.array([120, 40, 260, 280], dtype=np.float32)
        self.assertEqual(classify_pose(kpts, base, (540, 960), carried, None, False), "LIFTING")
        self.assertEqual(classify_pose(kpts, carried, (540, 960), base, None, False), "LIFTED")

    def test_a_clinch_is_not_a_strike_even_if_the_hand_is_fast(self):
        box = np.array([50, 30, 160, 370], dtype=np.float32)
        label = classify_pose(_standing(), box, (720, 720), None, None, True)
        self.assertEqual(label, "STRIKING")
        opponent = np.array([90, 40, 250, 400], dtype=np.float32)
        held = classify_pose(_standing(wrist_right=(180, 120)), box, (720, 720), opponent, None, True)
        self.assertEqual(held, "GRAPPLING")

    def test_close_up_when_the_body_is_out_of_frame(self):
        kpts = _blank()
        _put(kpts, NOSE, 360, 300)
        box = np.array([40, 40, 680, 680], dtype=np.float32)
        label = classify_pose(kpts, box, (720, 720), None, None, False)
        self.assertEqual(label, "CLOSE-UP")


class SlotTests(unittest.TestCase):
    def test_left_fighter_is_pose_one_and_identity_holds(self):
        bank = SlotBank()
        dets = [
            {"id": 7, "box": np.array([400, 80, 620, 520], dtype=np.float32), "area": 220 * 440},
            {"id": 3, "box": np.array([40, 100, 230, 540], dtype=np.float32), "area": 190 * 440},
        ]
        first = bank.update(dets)
        by_slot = {slot: det["id"] for slot, det, _flag in first}
        self.assertEqual(by_slot[1], 3)
        self.assertEqual(by_slot[2], 7)
        self.assertTrue(all(flag is False for _slot, _det, flag in first))

        second = bank.update(dets)
        self.assertTrue(all(flag is True for _slot, _det, flag in second))

        bank.missing = [100, 100]
        bank.track_ids = [None, None]
        replacement = [{"id": 9, "box": np.array([30, 80, 200, 500], dtype=np.float32), "area": 170 * 420}]
        third = bank.update(replacement)
        self.assertEqual(third[0][0], 1)
        self.assertFalse(third[0][2])

    def test_two_largest_people_win_over_a_small_one_on_the_left(self):
        bank = SlotBank()
        dets = [
            {"id": 1, "box": np.array([10, 200, 70, 280], dtype=np.float32), "area": 60 * 80},
            {"id": 2, "box": np.array([80, 80, 300, 560], dtype=np.float32), "area": 220 * 480},
            {"id": 3, "box": np.array([360, 90, 640, 560], dtype=np.float32), "area": 280 * 470},
        ]
        assigned = {slot: det["id"] for slot, det, _flag in bank.update(dets)}
        self.assertEqual(assigned[1], 2)
        self.assertEqual(assigned[2], 3)


def _fighter(slot, box, kpts):
    kpts = np.asarray(kpts, dtype=np.float32)
    return {
        "slot": slot,
        "box": np.asarray(box, dtype=np.float32),
        "kpts": kpts,
        "fresh": kpts[:, 2] >= 0.4,
        "scale": body_scale(kpts, box),
    }


class EyeTests(unittest.TestCase):
    def test_a_missing_eye_is_mirrored_through_the_nose(self):
        kpts = _standing()
        kpts[L_EYE, 2] = 0
        kpts[R_EYE] = (118, 36, 0.9)
        done = complete_eyes(kpts, np.array([50, 30, 160, 370], dtype=np.float32))
        self.assertGreater(float(done[L_EYE, 2]), 0.2)
        self.assertLess(abs(float(done[L_EYE, 0]) - 82.0), 2.0)

    def test_both_eyes_are_placed_when_the_face_has_only_a_nose(self):
        kpts = _standing()
        kpts[L_EYE, 2] = 0
        kpts[R_EYE, 2] = 0
        done = complete_eyes(kpts, np.array([50, 30, 160, 370], dtype=np.float32))
        self.assertGreater(float(done[L_EYE, 2]), 0.2)
        self.assertGreater(float(done[R_EYE, 2]), 0.2)
        self.assertLess(float(done[L_EYE, 1]), float(kpts[NOSE, 1]))
        self.assertLess(float(done[R_EYE, 1]), float(kpts[NOSE, 1]))


class SmootherTests(unittest.TestCase):
    def test_a_swapped_wrist_does_not_jump_across_the_body(self):
        box = np.array([50, 30, 160, 370], dtype=np.float32)
        smoother = KeypointSmoother()
        original = _standing()
        smoother.apply(1, original, box)
        swapped = _standing()
        swapped[[L_WRIST, R_WRIST]] = swapped[[R_WRIST, L_WRIST]]
        output, _fresh = smoother.apply(1, swapped, box)
        self.assertLess(abs(float(output[L_WRIST, 0]) - 68.0), 20.0)
        self.assertGreater(float(output[R_WRIST, 0]), 110.0)


class StrikeTests(unittest.TestCase):
    def test_a_punch_that_enters_the_opponent_is_landed(self):
        tracker = StrikeTracker(fps=30)
        opponent_box = (220, 40, 380, 430)
        opponent = _fighter(2, opponent_box, _standing())
        # Keep the opponent on the right so the boxes do not matter for his own limbs.
        opponent["box"] = np.array(opponent_box, dtype=np.float32)
        opponent["kpts"] = _standing()
        opponent["kpts"][:, 0] += 250
        opponent["fresh"] = opponent["kpts"][:, 2] >= 0.4
        opponent["scale"] = body_scale(opponent["kpts"], opponent["box"])

        path = [(132, 180)] * 6 + [(160, 150), (190, 130), (230, 115), (270, 105), (300, 100)]
        path += [(300, 100)] * 20
        for frame, wrist in enumerate(path):
            attacker_kpts = _standing(wrist_right=wrist)
            # Keep the elbow on the forearm so the punch counts as extended.
            attacker_kpts[R_ELBOW, 0] = 120 + (wrist[0] - 120) * 0.55
            attacker_kpts[R_ELBOW, 1] = 80 + (wrist[1] - 80) * 0.55
            attacker = _fighter(1, (40, 20, 210, 420), attacker_kpts)
            tracker.update(frame, [attacker, opponent])
        tracker.finish(len(path), [])
        punches = [event for event in tracker.events if event["kind"] == "PUNCH" and event["slot"] == 1]
        self.assertTrue(punches, "expected a punch event")
        self.assertEqual(punches[0]["result"], "LANDED")


if __name__ == "__main__":
    unittest.main()
