"""Export two full-size, synthetic, double-precision Shot Spotter passes."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


STREAMS = dict(ball=48, scene=768, action=512, motion=51, audio=48)
DTYPE = torch.float64


def inputs():
    """Start at aligned descriptors, without video, backbone weights or labels."""
    index = np.arange(96)
    seconds = index / 4
    raw = torch.zeros((2, 96, sum(STREAMS.values())), dtype=DTYPE)
    ball, scene, action, motion, audio = (part.numpy() for part in raw.split(
        list(STREAMS.values()), dim=2
    ))

    # Same normalized image coordinates in both clips, including the first
    # sample where the ball has left the foot (index 48).
    knots = [0, 9, 23, 35, 44, 47, 48, 49, 50, 51, 52, 53, 65, 81, 95]
    x = np.interp(index, knots, [.34, .42, .32, .40, .525, .555, .63, .694,
                                 .748, .789, .815, .824, .78, .56, .52])
    y = np.interp(index, knots, [.53, .61, .53, .67, .608, .603, .57, .534,
                                 .504, .481, .467, .465, .48, .61, .49])
    vx = 4 * np.diff(x, prepend=x[0])
    vy = 4 * np.diff(y, prepend=y[0])
    ball[:, :, 1], ball[:, :, 2] = x, y
    ball[:, :, 8], ball[:, :, 9] = vx, vy
    ball[:, :, 10] = np.hypot(vx, vy)
    ball[:, :, 17], ball[:, :, 18] = .86, .44
    ball[:, :, 24] = ((.86 - x)*vx + (.44 - y)*vy) / np.hypot(.86 - x, .44 - y)
    counts = [0, 12, 26, 36, 44, 48, 52, 59, 70, 85, 95]
    ball[0, :, 31] = np.rint(np.interp(index, counts, [4, 3, 5, 4, 5, 7, 7, 4, 3, 5, 4]))
    ball[1, :, 31] = np.rint(np.interp(index, counts, [4, 3, 5, 4, 3, 2, 2, 4, 3, 5, 4]))

    # Two illustrative channels per stream. The timing is shared, but the
    # crowded scene, forceful motion and second reaction differ by clip.
    def pulse(center, width):
        return np.exp(-.5 * ((seconds - center) / width)**2)

    kick, reaction = pulse(12, .28), pulse(13, .26)
    background = .12 * np.sin(2.4 * seconds) + .09 * np.cos(1.7 * seconds)
    scene[:, :, 0] = .30 + .07 * ball[:, :, 31] + .35 * background
    scene[:, :, 1] = .88 - .06 * ball[:, :, 31] + .03 * np.sin(seconds)
    action[:, :, 0] = .25 + background
    action[:, :, 1] = .36 + background
    action[0, :, 0] += .95 * kick + .83 * reaction
    action[1, :, 1] += .90 * kick + .3 * reaction
    action[:, 1::2] = action[:, 0::2]  # 2 Hz R3D descriptors on the 4 Hz time grid
    # Compensated brightness differences, row 2 in the 4 x 6 motion grid.
    motion[:, :, 18] = .017 + .04 * background + .033 * kick
    motion[:, :, 19] = .014 + .038 * background + .026 * kick
    motion[0, :, 18] += .028 * reaction
    motion[1, :, 19] += .012 * reaction
    # Mean, maximum and population std of four synthetic log1p subframes
    # per band: two at mean - .125 and two at mean + .125.
    audio[:, :, 0] = 1.4 + 2 * background + .65 * kick
    audio[:, :, 1] = 1.1 + .15 * np.cos(3 * seconds) + .52 * kick
    audio[0, :, 0] += .80 * reaction
    audio[0, :, 1] += .59 * reaction
    audio[:, :, 16:18] = audio[:, :, :2] + .125
    audio[:, :, 32:34] = .125
    mean = raw.mean(dim=1, keepdim=True)
    std = raw.std(dim=1, correction=0, keepdim=True)
    z = (raw - mean) / std.clamp_min(1e-4)
    return dict(raw=raw, mean=mean, std=std, x=z.clamp(-6, 6))


def weights(height, width, columns, values):
    matrix = torch.zeros((height, width), dtype=DTYPE)
    matrix[:len(values), columns] = torch.tensor(values, dtype=DTYPE)
    return matrix


def normalize(section, name, x):
    """Store the running statistics and affine parameters used at inference."""
    params = []
    for suffix, fill, first, second in (
        ("Mean", 0, .03, -.02),
        ("Var", 1, 1.1, .90),
        ("Gamma", 1, 1.04, .94),
        ("Beta", 0, .02, -.01),
    ):
        param = torch.full((x.size(1),), fill, dtype=DTYPE)
        param[0], param[1] = first, second
        params.append(param)
        section[name + suffix] = param[:, None]
    section[name] = F.batch_norm(x, *params, training=False, eps=1e-5)
    return section[name]


def stem(x, columns, values):
    w = weights(32, x.size(1), columns, values)
    x = F.dropout1d(x, p=.2 if x.size(1) > 100 else .07, training=False)
    layer = dict(w=w, conv=F.conv1d(x, w[..., None]))
    layer["out"] = F.silu(normalize(layer, "bn", layer["conv"]))
    return layer


def residual(x, dilation):
    layer = {}
    layer["act1"] = F.silu(normalize(layer, "bn1", x))
    # Columns in the exported matrix are ordered (tap, channel).
    w3 = weights(128, 384, [0, 1, 128, 129, 256, 257], [
        [.20, -.02, .37, .03, .16, -.03],
        [.02, .18, -.03, .33, .01, .21],
    ])
    layer["w3"] = w3
    kernel = w3.reshape(128, 3, 128).transpose(1, 2)
    layer["conv3"] = F.conv1d(layer["act1"], kernel, padding=dilation, dilation=dilation)
    layer["act2"] = F.silu(normalize(layer, "bn2", layer["conv3"]))
    projected = F.dropout1d(layer["act2"], p=.2, training=False)
    layer["w1"] = weights(128, 128, [0, 1], [[.14, -.02], [-.01, .14]])
    layer["conv1"] = F.conv1d(projected, layer["w1"][..., None])
    layer["out"] = x + layer["conv1"]
    return layer


def head(x):
    layer = {}
    layer["act"] = F.silu(normalize(layer, "bn", x))
    layer["w"] = weights(5, 128, [0, 1], [
        [1.23, -.65], [.024, -.012], [-.66, 1.03], [.28, -.03], [.04, .11],
    ])
    layer["bias"] = torch.tensor([-2.10, -.03, -2.1, -3.6, -3.5], dtype=DTYPE)[:, None]
    layer["conv"] = F.conv1d(layer["act"], layer["w"][..., None])
    layer["z"] = (layer["conv"] + layer["bias"]).transpose(1, 2)
    layer["scores"] = layer["z"].sigmoid()
    layer["scores"][:, :, 1] = layer["z"][:, :, 1]  # signed offset in seconds
    return layer


@torch.inference_mode()
def forward():
    layers = {"input": inputs()}
    streams = layers["input"]["x"].transpose(1, 2).split(list(STREAMS.values()), dim=1)
    layers["ball"] = stem(streams[0], [10, 24, 31], [[.38, .22, 0], [0, 0, .70]])
    layers["scene"] = stem(streams[1], [0, 1], [[.55, -.25], [-.25, .55]])
    layers["action"] = stem(streams[2], [0, 1], [[.62, 0], [0, .73]])
    layers["motion"] = stem(streams[3], [18, 19], [[.53, 0], [0, .68]])
    layers["audio"] = stem(streams[4], [0, 1], [[.3, 0], [0, .4]])
    branches = torch.cat([layers[name]["out"] for name in STREAMS], dim=1)
    w = weights(128, 160, [0, 1, 32, 33, 64, 65, 96, 97, 128, 129], [
        [.25, .31, .28, -.04, .32, -.06, .12, .015, .14, .05],
        [.25, -.18, -.03, .39, -.06, .43, .06, .12, .02, .09],
    ])
    x = F.conv1d(branches, w[..., None])
    layers["fusion"] = dict(w=w, out=x)
    for i, dilation in enumerate([1, 2, 4, 8, 16, 1], start=1):
        block = residual(x, dilation)
        layers[f"r{i}"] = block
        x = block["out"]
    layers["head"] = head(x)
    return layers


def pack(name, tensor):
    """Save shared parameters once. Each example retains its own batch axis."""
    array = tensor.numpy()
    if array.ndim == 3:
        a, b = array[0:1], array[1:2]
        if name in ("mean", "std"):
            a, b = a[0], b[0]
    else:
        a = b = array
    saved = {"shape": list(a.shape)}
    sparse = np.count_nonzero(a) < a.size / 4
    for key, sample in (("nz" if sparse else "v", a), ("nb" if sparse else "b", b)):
        if key in ("nb", "b") and np.array_equal(a, b):
            continue
        flat = sample.ravel()
        if sparse:
            saved[key] = [[int(i), float(flat[i])] for i in np.flatnonzero(flat)]
        else:
            saved[key] = flat.tolist()
    return saved


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = Path(__file__).resolve().parents[2] / "docs/Xbotgo/shot/data"
    data.mkdir(parents=True, exist_ok=True)
    for section, tensors in forward().items():
        payload = {name: pack(name, tensor) for name, tensor in tensors.items()}
        text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        (data / f"{section}.json").write_text(text + "\n", encoding="utf-8", newline="\n")
