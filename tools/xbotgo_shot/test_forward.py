"""Independent checks of the Shot lesson's saved examples."""

import json
import math
from pathlib import Path
import unittest

import numpy as np

import generate

DATA = Path(__file__).resolve().parents[2] / "docs/Xbotgo/shot/data"


def unpack(encoded, variant):
    shape = encoded["shape"]
    if "v" in encoded:
        flat = encoded.get("b", encoded["v"]) if variant else encoded["v"]
        return np.asarray(flat, dtype=float).reshape(shape)
    pairs = encoded.get("nb", encoded["nz"]) if variant else encoded["nz"]
    flat = np.zeros(np.prod(shape))
    last = -1
    for i, value in pairs:
        if not last < i < flat.size or value == 0:
            raise ValueError("Noncanonical sparse tensor")
        flat[i] = value
        last = i
    return flat.reshape(shape)


class ShotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces = [generate.forward(v) for v in ("A", "B")]
        cls.raw = np.concatenate([trace["input"]["raw"].numpy() for trace in cls.traces])

    def test_sampling_and_physical_ranges_at_the_feature_boundary(self):
        ball, scene, action, motion, audio = np.split(self.raw, [48, 816, 1328, 1379], axis=2)
        np.testing.assert_array_equal(action[:, 0::2], action[:, 1::2])
        self.assertGreater(action[:, :, :2].min(), 0)
        self.assertGreater(motion[:, :, 18:20].min(), 0)
        self.assertLess(motion[:, :, 18:20].max(), 1)
        self.assertGreaterEqual(audio.min(), 0)
        self.assertTrue(np.all(audio[:, :, :16] <= audio[:, :, 16:32]))
        self.assertFalse(np.allclose(scene[0], scene[1]))
        pos = ball[:, :, 1:3]
        delta = np.diff(pos, axis=1, prepend=pos[:, :1]) / .25
        np.testing.assert_allclose(ball[:, :, 10], np.linalg.norm(delta, axis=2))
        to_goal = ball[:, :, 17:19] - pos
        closing = (delta * to_goal).sum(axis=2) / np.linalg.norm(to_goal, axis=2)
        np.testing.assert_allclose(ball[:, :, 24], closing)

    def test_descriptors_use_their_native_timestamps_including_odd_eighths(self):
        for variant, trace in zip(("A", "B"), self.traces, strict=True):
            action, motion, audio = (trace["input"][key].numpy()[0]
                                     for key in ("action2", "motion8", "audio8"))
            for i in range(192):
                t = i / 8
                base = .12 * math.sin(2.4 * t) + .09 * math.cos(1.7 * t)
                kick = math.exp(-((t - 12)**2) / (2 * .28**2))
                echo = math.exp(-((t - 13)**2) / (2 * .26**2))
                shot = variant == "A"
                if i % 4 == 0:
                    np.testing.assert_allclose(action[i // 4, :2], [
                        .25 + base + shot * (.95 * kick + .83 * echo),
                        .36 + base + (not shot) * (.90 * kick + .30 * echo),
                    ], rtol=1e-12)
                np.testing.assert_allclose(motion[i, 18:20], [
                    .017 + .04 * base + .033 * kick + shot * .028 * echo,
                    .014 + .038 * base + .026 * kick + (not shot) * .012 * echo,
                ], rtol=1e-12)
                means = np.array([1.4 + 2 * base + .65 * kick + shot * .8 * echo,
                                  1.1 + .15 * math.cos(3 * t) + .52 * kick + shot * .59 * echo])
                frames = means + np.array([[-.125], [-.125], [.125], [.125]])
                expected = [frames.mean(0), frames.max(0), frames.std(0)]
                np.testing.assert_allclose(audio[i].reshape(3, 16)[:, :2], expected, rtol=1e-12)

    def test_every_published_operation_matches_numpy(self):
        for variant in range(2):
            with self.subTest(variant=variant):
                self.check_trace(variant)

    def check_trace(self, variant):
        data = {}
        for file in DATA.glob("*.json"):
            for name, encoded in json.loads(file.read_text("utf-8")).items():
                data[file.stem, name] = unpack(encoded, variant)

        def check(section, name, expected):
            published = data.pop((section, name))
            self.assertEqual(published.shape, expected.shape, (section, name))
            np.testing.assert_allclose(published, expected, rtol=1e-11, atol=1e-11,
                                       err_msg=f"{section}.{name}")
            return expected

        def read(section, name, shape):
            matrix = data.pop((section, name))
            self.assertEqual(matrix.shape, shape, (section, name))
            return matrix

        def batch_norm(section, name, x):
            mean, var, scale, offset = [
                read(section, name + suffix, (x.shape[1], 1))
                for suffix in ("Mean", "Var", "Gamma", "Beta")
            ]
            return check(section, name, (x - mean) / np.sqrt(var + 1e-5) * scale + offset)

        def silu(x):
            return x / (1 + np.exp(-x))

        raw = read("input", "raw", (1, 96, 1427))
        action = read("input", "action2", (1, 48, 512))
        motion = read("input", "motion8", (1, 192, 51))
        audio = read("input", "audio8", (1, 192, 48))
        aligned = np.concatenate([raw[:, :, :816], np.repeat(action, 2, axis=1),
                                  motion[:, ::2], audio[:, ::2]], axis=2)
        np.testing.assert_array_equal(raw, aligned)
        values = standardize(aligned)
        for name, matrix in values.items():
            check("input", name, matrix if name == "x" else matrix[0])
        branches = []
        start = 0
        for name, width in zip(("ball", "scene", "action", "motion", "audio"),
                               (48, 768, 512, 51, 48), strict=True):
            x = values["x"][:, :, start:start+width].transpose(0, 2, 1)
            projected = check(name, "conv", read(name, "w", (32, width)) @ x)
            branches.append(check(name, "out", silu(batch_norm(name, "bn", projected))))
            start += width

        joined = np.concatenate(branches, axis=1)
        x = check("fusion", "out", read("fusion", "w", (128, 160)) @ joined)
        for i, d in enumerate((1, 2, 4, 8, 16, 1), start=1):
            section = f"r{i}"
            act1 = check(section, "act1", silu(batch_norm(section, "bn1", x)))
            padded = np.pad(act1, ((0, 0), (0, 0), (d, d)))
            taps = np.concatenate([padded[:, :, k:k+96] for k in (0, d, 2*d)], axis=1)
            mixed = check(section, "conv3", read(section, "w3", (128, 384)) @ taps)
            act2 = check(section, "act2", silu(batch_norm(section, "bn2", mixed)))
            update = check(section, "conv1", read(section, "w1", (128, 128)) @ act2)
            x = check(section, "out", x + update)

        act = check("head", "act", silu(batch_norm("head", "bn", x)))
        conv = check("head", "conv", read("head", "w", (5, 128)) @ act)
        z = check("head", "z", (conv + read("head", "bias", (5, 1))).transpose(0, 2, 1))
        scores = z.copy()
        cls = [0, 2, 3, 4]
        scores[:, :, cls] = 1 / (1 + np.exp(-z[:, :, cls]))
        check("head", "scores", scores)
        self.assertEqual(list(data), [], "Unchecked tensors")

    def test_published_tensors_match_both_cpu_passes(self):
        self.assertEqual({p.stem for p in DATA.glob("*.json")}, set(self.traces[0]))
        for section in self.traces[0]:
            saved = json.loads((DATA / f"{section}.json").read_text("utf-8"))
            for variant, layers in enumerate(self.traces):
                self.assertEqual(set(layers[section]), set(saved))
                for name, tensor in layers[section].items():
                    with self.subTest(section=section, name=name, variant=variant):
                        trace = tensor.numpy()
                        if trace.ndim == 3:
                            self.assertEqual(trace.shape[0], 1)
                        elif section != "input":
                            np.testing.assert_array_equal(trace, self.traces[0][section][name].numpy())
                        published = unpack(saved[name], variant)
                        self.assertEqual(published.shape, trace.shape)
                        self.assertTrue(np.isfinite(published).all())
                        np.testing.assert_allclose(published, trace, rtol=1e-12, atol=1e-12)

    def test_same_weights_allow_two_nearby_shot_peaks_and_a_back_pass(self):
        a, b = (trace["head"]["scores"].numpy()[0] for trace in self.traces)
        self.assertEqual(a[:, 0].argmax(), 48)
        self.assertTrue(.86 < a[48, 0] < .94)
        self.assertTrue(.5 < a[52, 0] < a[48, 0])
        self.assertGreater(a[52, 0], max(a[51, 0], a[53, 0]))
        self.assertTrue(.01 < abs(a[48, 1]) < .20)
        self.assertLess(b[:, 0].max(), .5)
        self.assertGreater(b[48, 2], .80)
        self.assertLess(a[48, 2], .5)

    def test_two_clips_have_the_same_ball_path_and_different_context(self):
        raw = self.raw
        self.assertEqual(raw.shape, (2, 96, 1427))
        np.testing.assert_array_equal(raw[0, :, :31], raw[1, :, :31])
        np.testing.assert_allclose(raw[:, 48, 1:3], [[.63, .57]] * 2)
        self.assertEqual(raw[0, :, 10].argmax(), 48)
        self.assertGreater(raw[0, 48, 31], raw[1, 48, 31])


def standardize(raw):
    mean = raw.mean(axis=1)
    std = raw.std(axis=1)
    z = (raw - mean[:, None]) / np.maximum(std[:, None], 1e-4)
    return dict(mean=mean[:, None], std=std[:, None], x=z.clip(-6, 6))
