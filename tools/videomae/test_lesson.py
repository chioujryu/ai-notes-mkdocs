"""Validate the published numerical slices against the actual full pass."""
import json
import math
import unittest
import torch
from clip import read_clip, WEIGHTS, SITE


@unittest.skipUnless(WEIGHTS.exists(), 'Download the pinned VideoMAE weights for the numerical checks')
class TestWorkbook(unittest.TestCase):
    def check_item(self, computed, published, path):
        if isinstance(computed, dict):
            self.assertEqual(computed.keys(), published.keys(), path)
            for key in computed:
                self.check_item(computed[key], published[key], f'{path}.{key}')
        elif isinstance(computed, list):
            self.assertEqual(len(computed), len(published), path)
            for i, (a,b) in enumerate(zip(computed,published)):
                self.check_item(a, b, f'{path}[{i}]')
        elif isinstance(computed, float):
            self.assertTrue(math.isclose(computed,published,rel_tol=1e-4,abs_tol=2e-5),
                            f'{path} {computed} != {published}')
        else:
            self.assertEqual(computed, published, path)

    def test_published_trace(self):
        from forward import run, load_weights
        rgb, meta = read_clip()
        result = run(rgb, load_weights())
        self.assertEqual(len(result['chapters']), 26)
        for name, chapter in result['chapters'].items():
            self.check_item(chapter, json.loads((SITE / f'data/{name}.json').read_text('utf8')), name)
            if 'heat' in chapter:
                self.assertAlmostEqual(sum(p for t in chapter['heat'] for row in t for p in row if p is not None),1.,5)
                self.assertEqual(len(chapter['groups']), 14)
        self.assertEqual(len(result['layers']), 16)
        self.assertTrue(torch.isfinite(result['pred']).all())
        self.assertAlmostEqual(result['mse'].item(), json.loads((SITE/'data/meta.json').read_text())['mse'],7)
