"""Jersey, referee, ball, and court filters without a video."""

from __future__ import annotations

import unittest

import numpy as np

from wwe_vision.jersey import classify_jersey, find_ball, looks_like_ball, on_court


def _solid(color, shape=(80, 48, 3)) -> np.ndarray:
    image = np.zeros(shape, dtype=np.uint8)
    image[:] = color
    return image


class JerseyTests(unittest.TestCase):
    def test_red_jersey_is_the_red_team(self):
        frame = _solid((30, 30, 190), (200, 120, 3))
        self.assertEqual(classify_jersey(frame, (10, 10, 110, 190)), "RED")

    def test_white_jersey_is_the_white_team(self):
        frame = _solid((235, 235, 235), (200, 120, 3))
        self.assertEqual(classify_jersey(frame, (10, 10, 110, 190)), "WHITE")

    def test_a_red_number_on_white_stays_white(self):
        frame = _solid((235, 235, 235), (200, 120, 3))
        frame[50:90, 45:75] = (30, 30, 190)
        self.assertEqual(classify_jersey(frame, (10, 10, 110, 190)), "WHITE")

    def test_red_jersey_with_black_shorts_stays_red(self):
        frame = _solid((30, 30, 190), (200, 120, 3))
        frame[120:180, :, :] = (20, 20, 20)
        self.assertEqual(classify_jersey(frame, (10, 10, 110, 190)), "RED")

    def test_grey_shirt_is_the_referee(self):
        frame = _solid((130, 130, 130), (200, 120, 3))
        frame[120:180, :, :] = (25, 25, 25)
        self.assertEqual(classify_jersey(frame, (10, 10, 110, 190)), "REFEREE")

    def test_black_and_white_stripes_are_the_referee(self):
        frame = np.zeros((200, 120, 3), dtype=np.uint8)
        frame[:, 0:30] = 245
        frame[:, 30:60] = 15
        frame[:, 60:90] = 245
        frame[:, 90:120] = 15
        self.assertEqual(classify_jersey(frame, (0, 0, 120, 200)), "REFEREE")

    def test_an_orange_patch_is_the_ball(self):
        frame = _solid((30, 140, 240), (40, 40, 3))
        self.assertTrue(looks_like_ball(frame, (2, 2, 38, 38)))

    def test_a_blue_patch_is_not_the_ball(self):
        frame = _solid((200, 40, 20), (40, 40, 3))
        self.assertFalse(looks_like_ball(frame, (2, 2, 38, 38)))


class CourtTests(unittest.TestCase):
    def test_a_player_on_the_floor_stays(self):
        self.assertTrue(on_court((400, 700, 560, 1100), (1080, 1918)))

    def test_the_crowd_in_the_stands_is_dropped(self):
        self.assertFalse(on_court((100, 40, 150, 110), (1080, 1918)))

    def test_the_scoreboard_strip_is_dropped(self):
        self.assertFalse(on_court((200, 1750, 400, 1900), (1080, 1918)))

    def test_the_bench_above_the_floor_is_dropped(self):
        self.assertFalse(on_court((80, 560, 200, 720), (1080, 1918)))

    def test_an_orange_circle_on_the_court_is_the_ball(self):
        frame = np.zeros((400, 300, 3), dtype=np.uint8)
        frame[:] = (180, 40, 20)
        yy, xx = np.ogrid[:400, :300]
        circle = (xx - 180) ** 2 + (yy - 250) ** 2 <= 12 ** 2
        frame[circle] = (30, 150, 245)
        found = find_ball(frame)
        self.assertIsNotNone(found)
        self.assertGreater(float(found[0]), 150)


if __name__ == "__main__":
    unittest.main()
