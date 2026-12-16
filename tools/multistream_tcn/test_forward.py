"""Check the lesson at the same JSON interface used by the reader."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from generate import OUT, generate


class LessonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            generate(folder)
            cls.data = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                        for p in folder.glob("*.json")}

    def test_published_values_match_the_generator(self):
        self.assertEqual({p.stem for p in OUT.glob("*.json")}, set(self.data))
        for name, result in self.data.items():
            published = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
            if name == "labels":
                self.assertEqual(published, result)
                continue
            self.assertEqual(published.keys(), result.keys())
            for key, expected in result.items():
                actual = published[key]
                self.assertEqual(actual.keys(), expected.keys())
                self.assertEqual(actual["shape"], expected["shape"])
                for field in expected.keys() - {"shape"}:
                    np.testing.assert_allclose(actual[field], expected[field],
                                               rtol=1e-12, atol=1e-12,
                                               err_msg=f"{name}.{key}.{field}")

    def tensor(self, section, key, run="A"):
        spec = self.data[section][key]
        if "nz" in spec:
            values = np.zeros(spec["shape"])
            for index, value in spec["nz"]:
                values.flat[index] = value
            return values
        seq = spec["b"] if run == "B" and "b" in spec else spec["v"]
        return np.asarray(seq).reshape(spec["shape"])

    def test_only_voice_changes_at_input(self):
        for name, shape in [("acc", (1, 800, 3)), ("gyro", (1, 800, 3)),
                            ("audio", (1, 420, 13)), ("phone", (1, 34))]:
            a = self.tensor("input", name)
            b = self.tensor("input", name, "B")
            self.assertEqual(a.shape, shape)
            if name == "audio":
                expected = np.zeros(420, dtype=bool)
                for start, stop in [(0, 65), (100, 169), (206, 278), (326, 398)]:
                    expected[start:stop] = True
                np.testing.assert_array_equal(np.any(a[0] != b[0], axis=-1), expected)
            else:
                np.testing.assert_array_equal(a, b)
        self.assertEqual(np.flatnonzero(self.tensor("input", "phone")).tolist(),
                         [2, 7, 11, 15, 18, 24, 27, 28])

    def check_tensor(self, section, key, run, expected):
        actual = self.tensor(section, key, run)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_every_grouped_conv_by_explicit_windows(self):
        for run in ("A", "B"):
            for name in ("acc", "gyro", "audio"):
                kernels = (8, 6) if name == "audio" else (64, 32)
                lengths = (207, 101) if name == "audio" else (369, 169)
                x = self.tensor("input", name, run)
                for i, (k, length, channels) in enumerate(zip(kernels, lengths, (32, 64)), 1):
                    part = f"{name}{i}"
                    filt = self.tensor(part, "k")
                    w = self.tensor(part, "w")
                    bias = self.tensor(part, "bias")
                    self.assertEqual(filt.shape, (k, x.shape[2]))
                    self.assertEqual(w.shape, (x.shape[2], channels))
                    self.assertEqual(bias.shape, (channels,))
                    d = np.stack([(x[:, 2*t:2*t+k] * filt).sum(axis=1)
                                  for t in range(length)], axis=1)
                    m = d @ w
                    z = m + bias
                    x = np.maximum(z, 0)
                    for key, value in [("d", d), ("m", m), ("z", z), ("y", x)]:
                        self.check_tensor(part, key, run, value)
                self.check_tensor("pool", name, run, x.max(axis=1))

    def test_context_and_51_independent_outputs(self):
        labels = self.data["labels"]
        self.assertEqual(len(labels), 51)
        self.assertEqual(len(set(labels)), 51)
        self.assertEqual((labels[44], labels[46]), ("Talking", "Walking"))
        for run in ("A", "B"):
            def affine(name, x, width):
                w, bias = self.tensor(name, "w"), self.tensor(name, "bias")
                self.assertEqual(w.shape, (x.shape[1], width))
                self.assertEqual(bias.shape, (width,))
                m = x @ w
                z = m + bias
                y = 1 / (1 + np.exp(-z)) if name == "head" else np.maximum(0, z)
                for key, value in [("m", m), ("z", z), ("y", y)]:
                    self.check_tensor(name, key, run, value)
                return y

            phone = affine("phone", self.tensor("input", "phone", run), 64)
            sensors = [self.tensor("pool", name, run) for name in ("acc", "gyro", "audio")]
            x = np.concatenate([*sensors, phone], axis=1)
            self.check_tensor("merge", "x", run, x)
            hidden = affine("fc1", x, 2048)
            hidden = affine("fc2", hidden, 1024)
            scores = affine("head", hidden, 51)
            above_half = [labels[i] for i in np.flatnonzero(scores >= 0.5)]
            self.assertEqual(above_half, ["Walking"] if run == "A" else ["Talking", "Walking"])
        self.assertEqual(self.tensor("head", "y")[0, 46], self.tensor("head", "y", "B")[0, 46])
