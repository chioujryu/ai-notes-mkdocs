import unittest
import torch
import scene
from vision import encode
from workbook import Book


class VisionTest(unittest.TestCase):
    def test_rgb_to_projector(self):
        results = []
        for swap in (False, True):
            book = Book()
            z = encode(scene.render(swap), book)
            self.assertEqual(tuple(z.shape), (576, 4096))
            self.assertEqual(len(book.chapters['va']), 24)
            self.assertEqual(len(book.chapters['vq']), 24)
            self.assertEqual(book.facts['tap'], 23)
            self.assertTrue(torch.isfinite(z).all())
            self.assertGreater(z[294, 1].item(), 0)
            self.assertLess(z[305, 1].item(), 0)
            results.append(z)
        self.assertGreater(results[0][294, 0].item(), 0)
        self.assertLess(results[1][294, 0].item(), 0)
        self.assertLess(results[0][305, 0].item(), 0)
        self.assertGreater(results[1][305, 0].item(), 0)


class DecodeTest(unittest.TestCase):
    def test_question_and_pixels_both_matter(self):
        from decoder import answer, tokenizer
        sp = tokenizer()
        for swapped, expected, other in [(False,2654,7933), (True,7933,2654)]:
            b = Book()
            features = encode(scene.render(swapped), b)
            ids = answer(features, b, sp, 'left', check=True)
            self.assertEqual(ids, [expected, 2])
            self.assertEqual(b.facts['length'], 637)
            self.assertEqual(b.facts['direction'], 620)
            self.assertEqual(len(b.chapters['cache']),32)
            self.assertEqual(answer(features, Book(), sp, 'right'), [other, 2])
