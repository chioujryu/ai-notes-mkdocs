"""Reference coordinates count from zero throughout the lesson."""
import unittest
import numpy as np
import torch
from clip import read_clip, tube_mask, cube_rows, position

class TestClip(unittest.TestCase):
    def test_frames_order_and_mask(self):
        rgb, meta = read_clip()
        self.assertEqual(tuple(rgb.shape), (16, 224, 224, 3))
        self.assertEqual(meta['frames'], list(range(61,122,4)))
        self.assertEqual(rgb[6,104,96].tolist(), [87,58,60])
        mask = tube_mask()
        self.assertEqual(int(mask.sum()), 1408)
        self.assertTrue((mask.view(8,-1) == mask[:196]).all())
        self.assertEqual(torch.where(~mask)[0][70].item(), 677)
        self.assertEqual(torch.where(mask)[0][607].item(), 678)
        # Independent spatial and temporal slice, pixels in RGB order
        x = torch.from_numpy(rgb).permute(3,0,1,2).unsqueeze(0)
        cubes = cube_rows(x)
        self.assertEqual(tuple(cubes.shape),(1,1568,1536))
        np.testing.assert_array_equal(cubes[0,677],rgb[6:8,96:112,80:96].flatten())
        np.testing.assert_array_equal(cubes[0,678],rgb[6:8,96:112,96:112].flatten())

    def test_original_positions(self):
        for d in (768,384):
            p = position(d)
            self.assertEqual(tuple(p.shape),(1,1568,d))
            self.assertAlmostEqual(float(p[0,677,1]),np.cos(677),6)
            self.assertAlmostEqual(float(p[0,678,4]),np.sin(678 / 10000**(4/d)),6)
