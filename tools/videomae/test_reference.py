"""Check the teaching trace against a dense, operator-level VideoMAE forward pass."""
import unittest

import torch
import torch.nn.functional as F

from clip import WEIGHTS, read_clip


def positions(width):
    # Original one-dimensional sinusoid, computed independently in double precision.
    axis = torch.arange(0, width, 2, dtype=torch.float64)
    angles = torch.arange(1568)[:, None] / (10000.0 ** (axis / width))
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1).float()


def block(x, weights, prefix):
    def norm(x, name):
        key = prefix + name
        return F.layer_norm(x, (x.shape[-1],), weights[key + '.weight'], weights[key + '.bias'], eps=1e-6)

    def dense(x, name):
        key = prefix + name
        return F.linear(x, weights[key + '.weight'], weights[key + '.bias'])

    def heads(name, bias=None):
        key = prefix + 'attention.attention.'
        projected = F.linear(z, weights[key + name + '.weight'], weights[key + bias] if bias else None)
        return projected.unflatten(-1, (-1, 64)).transpose(1, 2)

    z = norm(x, 'layernorm_before')
    attended = F.scaled_dot_product_attention(heads('query', 'q_bias'), heads('key'), heads('value', 'v_bias'))
    y = x + dense(attended.transpose(1, 2).flatten(2), 'attention.output.dense')
    hidden = F.gelu(dense(norm(y, 'layernorm_after'), 'intermediate.dense'))
    return y + dense(hidden, 'output.dense')


def reference(rgb, weights):
    # Fixed seed-42 sites, independent of the sampler used to publish the lesson.
    sites = [2, 8, 11, 17, 37, 40, 47, 72, 83, 86, 89, 95, 99, 132, 142, 149, 150, 154, 176, 192]
    visible = torch.zeros(8, 196, dtype=torch.bool)
    visible[:, sites] = True
    visible = visible.flatten()

    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    frames = (torch.from_numpy(rgb).float() / 255 - mean) / std
    projection = 'videomae.embeddings.patch_embeddings.projection.'
    cubes = F.conv3d(frames.permute(3, 0, 1, 2).unsqueeze(0), weights[projection + 'weight'],
                     weights[projection + 'bias'], stride=(2, 16, 16))
    x = (cubes.flatten(2).transpose(1, 2) + positions(768))[:, visible]
    layers = []
    for i in range(12):
        x = block(x, weights, f'videomae.encoder.layer.{i}.')
        layers.append(x)

    normalized = F.layer_norm(x, (768,), weights['videomae.layernorm.weight'],
                              weights['videomae.layernorm.bias'], eps=1e-6)
    projected = F.linear(normalized, weights['encoder_to_decoder.weight'])
    pos = positions(384)
    x = torch.cat((projected + pos[visible], weights['mask_token'] + pos[~visible]), dim=1)
    for i in range(4):
        x = block(x, weights, f'decoder.decoder_layers.{i}.')
        layers.append(x)
    z = F.layer_norm(x[:, 160:], (384,), weights['decoder.norm.weight'], weights['decoder.norm.bias'], eps=1e-6)
    pred = F.linear(z, weights['decoder.head.weight'], weights['decoder.head.bias'])

    # Rebuild the RGB target in raster order with nonoverlapping windows.
    pixels = frames * std + mean
    windows = pixels.unfold(0, 2, 2).unfold(1, 16, 16).unfold(2, 16, 16)
    rows = windows.movedim(3, -1).reshape(1, 1568, 512, 3)[:, ~visible]
    centered = rows - rows.mean(dim=2, keepdim=True)
    target = (centered / (rows.std(dim=2, correction=1, keepdim=True) + 1e-6)).flatten(2)
    return layers, pred, target


@unittest.skipUnless(WEIGHTS.is_file(), 'Download the pinned VideoMAE weights for the reference pass')
class TestVideoMAEReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from forward import load_weights, run
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)
        cls.rgb, _ = read_clip()
        cls.weights = load_weights()
        cls.result = run(cls.rgb, cls.weights)

    @torch.inference_mode()
    def test_encoder_decoder_and_masked_pixel_loss(self):
        layers, pred, target = reference(self.rgb, self.weights)
        self.assertEqual(len(self.result['layers']), 16)
        # Fused SDPA, Conv3D and the expanded matrix products round differently.
        for i, (actual, expected) in enumerate(zip(self.result['layers'], layers)):
            with self.subTest(layer=i + 1):
                torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)
        torch.testing.assert_close(self.result['pred'], pred, atol=2e-4, rtol=1e-4)
        torch.testing.assert_close(self.result['target'], target, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(self.result['mse'], F.mse_loss(pred, target), atol=2e-6, rtol=2e-6)

    @torch.inference_mode()
    def test_masked_pixels_never_enter_predictions(self):
        from forward import run
        # Both frames of token 678 are hidden. Only target row 607 can change.
        altered = self.rgb.copy()
        altered[6:8, 96:112, 96:112] ^= 255
        changed = run(altered, self.weights)
        changed_rows = (changed['target'] != self.result['target']).any(-1)
        self.assertEqual(changed_rows.nonzero().tolist(), [[0, 607]])
        self.assertNotEqual(changed['mse'].item(), self.result['mse'].item())
        self.assertTrue(torch.equal(changed['pred'], self.result['pred']))
