"""Independent checks for the exact calculations in the lesson."""
import unittest
import numpy as np
import torch

from forward import haar, spatial_gate, locate, run
from court import frames, CENTERS

class Operators(unittest.TestCase):
    def test_haar_sign_order(self):
        x = torch.tensor([[[[.2, .4], [.6, 1.]]]])
        np.testing.assert_allclose(haar(x).flatten(), [1.1, -.5, -.3, .1], atol=1e-6)

    def test_pool_keys_then_normalize_positions(self):
        s = torch.zeros(1, 576, 46)
        s[0, 1, 2] = 8
        gate = spatial_gate(s)
        self.assertEqual(list(gate.shape), [1,1,18,32])
        e = np.exp(1 + 1 / 46)
        self.assertAlmostEqual(float(gate[0,0,0,1]), e / (575 + e), places=7)
        self.assertAlmostEqual(float(gate.sum()), 1., places=5)

    def test_center_uses_largest_bounding_box(self):
        p = np.full((288,512), .5)
        self.assertIsNone(locate(p))
        p[12, 16] = .99
        p[30:35, 45:51] = .51
        self.assertEqual(locate(p)['center'], [48,32])

class Rally(unittest.TestCase):
    def test_output_follows_input(self):
        base = run(frames())
        self.assertEqual(base.shape, (3,288,512))
        self.assertTrue(np.isfinite(base).all())
        self.assertIsNone(locate(run(frames(None))[0]))
        rev = run(frames()[::-1])
        np.testing.assert_allclose(base, rev[::-1], atol=1e-5)
        offset = [(x+32,y) for x,y in CENTERS]
        moved = run(frames(offset))
        for output, centers in [(base,CENTERS),(moved,offset)]:
            for plane, center in zip(output,centers):
                result = locate(plane)
                self.assertIsNotNone(result)
                self.assertLessEqual(np.linalg.norm(np.array(result['center']) - center), 5)

if __name__ == '__main__':
    unittest.main()
