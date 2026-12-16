"""Check what the tracker actually receives after the camera image is resized."""

import unittest

from court import CENTERS, frames
import cv2
import numpy as np


class CourtInput(unittest.TestCase):
    def test_same_court_with_three_time_ordered_shuttle_positions(self):
        expected = ((218, 146), (244, 165), (270, 184))
        self.assertEqual(CENTERS, expected)
        background, b, c = frames(None)
        np.testing.assert_array_equal(background, b)
        np.testing.assert_array_equal(background, c)
        still = cv2.resize(background, (512, 288))
        # At the second instant the white service line grazes the shuttle.
        self.assertGreater(int(still[168, 244].min()), 200)
        self.assertLess(int(still[165, 244].mean()), 150)
        for frame, (x, y) in zip(frames(), expected, strict=True):
            self.assertEqual(frame.shape, (720, 1280, 3))
            self.assertEqual(frame.dtype, np.uint8)
            small = cv2.resize(frame, (512, 288))
            delta = small.astype(float).mean(2) - still.mean(2)
            self.assertGreater(delta[y, x], 90)
            ys, xs = np.where(delta > 80)
            self.assertLess(abs(xs.mean() - x), 2)
            self.assertLess(abs(ys.mean() - y), 2)
            # The leading cork is warmer than the feathers. OpenCV stores BGR.
            blue, _, red = small[y + 1, x + 2]
            self.assertGreater(red, blue)
            delta[y-15:y+16, x-15:x+16] = 0
            self.assertEqual(np.count_nonzero(delta), 0)

    def test_fixed_position_is_static_and_does_not_mutate_other_frames(self):
        a, b, c = frames([(160, 130)] * 3)
        np.testing.assert_array_equal(a, b)
        a[:] = 0
        np.testing.assert_array_equal(b, c)
        self.assertGreater(int(b[325, 400].min()), 200)


if __name__ == "__main__":
    unittest.main()
