import unittest

import numpy as np
import torch

from scene import preprocess, render


class DockTests(unittest.TestCase):
    def test_same_rgb_counts_only_the_two_lamps_change_places(self):
        a, b = render(), render(swap=True)
        self.assertEqual(a.shape, (448, 672, 3))
        self.assertEqual(a.dtype, np.uint8)
        # Swap equal rectangles back. Pixel equality is stricter than matching
        # separate R, G and B histograms, which could still hide new colors.
        left, right = np.s_[200:276, 90:274], np.s_[200:276, 398:582]
        np.testing.assert_array_equal(a[left], b[right])
        np.testing.assert_array_equal(a[right], b[left])
        b[left], b[right] = b[right].copy(), b[left].copy()
        np.testing.assert_array_equal(a, b)
        self.assertGreater(int(a[238, 182, 0]), 220)
        self.assertLess(int(a[238, 182, 1]), 90)
        self.assertGreater(int(a[238, 490, 1]), 190)
        self.assertLess(int(a[238, 490, 0]), 90)

    def test_clip_padding_and_normalized_patch_centers(self):
        red = torch.tensor([1.79895041, -.95668540, -.72655629])
        green = torch.tensor([-1.39810502, 1.53460417, .24040818])
        colors = []
        for swap in (False, True):
            source = render(swap)
            padded, small, x = preprocess(source)
            self.assertEqual(padded.shape, (672, 672, 3))
            self.assertEqual(small.shape, (336, 336, 3))
            self.assertEqual(small.dtype, np.uint8)
            # Compare the full multiset of RGB triplets after resampling.
            colors.append(np.sort((small.astype(np.int32) @ [65536, 256, 1]).ravel()))
            self.assertEqual(x.shape, (1, 3, 336, 336))
            self.assertEqual(x.dtype, torch.float32)
            self.assertTrue(np.all(padded[:112] == (122, 116, 104)))
            self.assertTrue(np.all(padded[-112:] == (122, 116, 104)))
            np.testing.assert_array_equal(padded[112:-112], source)
            # Row 12, columns 6 and 17, in the 24 × 24 patch grid.
            for col, expected in zip((6, 17), (green, red) if swap else (red, green)):
                patch = x[0, :, 168:182, 14 * col:14 * col + 14]
                torch.testing.assert_close(patch[:, 7, 7], expected)
                torch.testing.assert_close(patch.mean((1, 2)), expected, atol=.06, rtol=0)
        np.testing.assert_array_equal(*colors)


if __name__ == "__main__":
    unittest.main()
