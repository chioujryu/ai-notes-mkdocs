"""Generate each section of the Multi-stream TCN lesson from two CPU passes."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parents[2] / "docs/vlm/multimodal/multi-stream-tcn/data"
DTYPE = torch.float64
# Teaching order follows the display order in Figure 5 of arXiv:1808.08766.
LABELS = [
    "At a bar", "At a party", "At a restaurant", "At home", "At main workplace",
    "At school", "At the gym", "Bathing-shower", "Bicycling", "Cleaning", "Computer work",
    "Cooking", "Doing laundry", "Dressing", "Drinking alcohol", "Drive-I am a passenger",
    "Drive-I am the driver", "Eating", "Elevator", "Exercise", "Grooming", "In a car",
    "In a class", "In a meeting", "Indoors", "Labwork", "Lying down", "On a bus",
    "On beach", "Outside", "Phone in bag", "Phone in hand", "Phone in pocket",
    "Phone on table", "Running", "Shopping", "Singing", "Sitting", "Sleeping",
    "Stairs-going down", "Stairs-going up", "Standing", "Strolling", "Surfing the internet",
    "Talking", "Toilet", "Walking", "Washing dishes", "Watching tv", "With co-workers",
    "With friends",
]


def inputs(talking):
    # Synthetic pocket IMU with a 1.8 Hz step and a slower leg swing.
    t = torch.arange(800, dtype=DTYPE) / 40
    p = 2 * torch.pi * 1.8 * t + 0.08 * torch.sin(2.1 * t)
    acc = torch.stack([
        0.30 + 1.05 * torch.sin(p) + 0.17 * torch.sin(2 * p),
        9.60 + 1.40 * torch.sin(p + 0.6) + 0.35 * torch.sin(2 * p),
        1.10 + 0.65 * torch.sin(p / 2) - 0.24 * torch.cos(p),
    ], dim=1)
    gyro = torch.stack([
        0.65 * torch.sin(p / 2) + 0.17 * torch.sin(p),
        0.42 * torch.sin(p + 0.4),
        0.55 * torch.cos(p / 2) - 0.12 * torch.sin(p),
    ], dim=1)

    # Synthetic MFCCs are the input to the network. No waveform is recorded.
    f = torch.arange(420, dtype=DTYPE)[:, None]
    c = torch.arange(13, dtype=DTYPE)
    base = [-5.3, 1.7, -0.9, 0.8, -0.5, 0.4, -0.32, 0.25, -0.18, 0.15, -0.13, 0.09, -0.08]
    audio = torch.tensor(base, dtype=DTYPE) + 0.12 * torch.cos(0.54 * f + c)
    audio += 0.04 * torch.sin(1.3 * f + 0.7 * c)
    if talking:
        delta = [4.35, 1.10, -0.8, 0.5, 0.3, -0.4, -0.25, 0.2, 0.18, -0.13, 0.10, -0.09, 0.08]
        envelope = 0.7 + 0.3 * torch.cos(0.91 * f)
        speech = envelope * torch.tensor(delta, dtype=DTYPE)
        for start, stop in [(0, 65), (100, 169), (206, 278), (326, 398)]:
            audio[start:stop] += speech[start:stop]

    # ExtraSensory's discrete columns 183–208 and 217–224, in that order.
    phone = torch.zeros(34, dtype=DTYPE)
    phone[[2, 7, 11, 15, 18, 24, 27, 28]] = 1
    return dict(acc=acc[None], gyro=gyro[None], audio=audio[None], phone=phone[None])


def filters(name, layer, channels):
    """Each filter has three temporal taps. Pointwise columns mix two axes."""
    kernel = ((8, 6) if name == "audio" else (64, 32))[layer - 1]
    outputs = 32 * layer
    k = torch.zeros(kernel, channels, dtype=DTYPE)
    w = torch.zeros(channels, outputs, dtype=DTYPE)
    bias = torch.full((outputs,), -0.03, dtype=DTYPE)
    if layer == 1 and name != "audio":
        # A first difference with two samples weighted on the right.
        k[0], k[5], k[-1] = -1, 0.75, 0.25
    else:
        k[0], k[2], k[-1] = 0.5, 0.25, 0.25
    for col in range(outputs):
        i = col % channels
        j = (i + 1 + (col // channels) % (channels - 1)) % channels
        w[i, col] = (0.8 - 0.05 * (col % 5)) * (-1 if col // channels % 2 else 1)
        w[j, col] = 0.2 if col % 2 == 0 else -0.2
    if layer == 1 and name == "audio":
        # Center the first coefficient near its quiet background level.
        w[0, 0], w[1, 0], bias[0] = 0.45, 0.1, 2.4
    return k, w, bias


def temporal(x, k, w, bias):
    # B,T,C -> B,C,T for grouped Conv1d. Store results as B,T,C throughout.
    d = F.conv1d(x.transpose(1, 2), k.T[:, None], stride=2, groups=x.shape[-1])
    d = d.transpose(1, 2)
    m = d @ w
    z = m + bias
    return dict(k=k, d=d, w=w, m=m, bias=bias, z=z, y=torch.relu(z))


def dense(x, width, examples, *, classify=False):
    """Sparse teaching weights, full-width CPU products for every output."""
    w = torch.zeros(x.shape[1], width, dtype=DTYPE)
    bias = torch.empty(width, dtype=DTYPE)
    for j in range(width):
        if j in examples:
            connections, offset = examples[j]
        else:
            # Small, deterministic background responses outside the worked paths.
            i = (19 * j + 3) % x.shape[1]
            other = (i + 1 + j % 13) % x.shape[1]
            connections = {i: 0.35, other: 0.15 if j % 2 else -0.15}
            offset = (-2.2 if classify else 0.08) - 0.04 * (j % 9)
        for row, value in connections.items():
            w[row, j] = value
        bias[j] = offset
    m = x @ w
    z = m + bias
    y = torch.sigmoid(z) if classify else torch.relu(z)
    return dict(w=w, m=m, bias=bias, z=z, y=y)


def forward(talking):
    result = {"input": inputs(talking), "pool": {}}
    for name in ("acc", "gyro", "audio"):
        x = result["input"][name]
        for layer in (1, 2):
            step = temporal(x, *filters(name, layer, x.shape[-1]))
            result[f"{name}{layer}"] = step
            x = step["y"]
        result["pool"][name] = x.amax(dim=1)
    result["phone"] = dense(result["input"]["phone"], 64, {
        0: ({2: 0.35, 15: 0.5, 24: 0.25}, -0.1),
    })
    # Dropout is the identity at inference.
    pooled = [result["pool"][key] for key in ("acc", "gyro", "audio")]
    merged = torch.cat([*pooled, result["phone"]["y"]], dim=1)
    result["merge"] = dict(x=merged)
    result["fc1"] = dense(merged, 2048, {
        0: ({128: 1, 192: 0.2}, -0.25),  # sound and phone state
        1: ({0: 1, 64: 0.8}, -0.1),      # acceleration and rotation
    })
    result["fc2"] = dense(result["fc1"]["y"], 1024, {
        0: ({0: 1.1, 1: 0.2}, -0.1),
        1: ({1: 1.2}, -0.15),
    })
    result["head"] = dense(result["fc2"]["y"], 51, {
        LABELS.index("Talking"): ({0: 3.2}, -3.7),
        LABELS.index("Walking"): ({1: 3.25}, -0.9),
    }, classify=True)
    return result


def encode(a, b, sparse=False):
    raw = a.flatten()
    spec = {"shape": list(a.shape)}
    if sparse:
        assert torch.equal(a, b)
        spec["nz"] = [[i, raw[i].item()] for i in raw.nonzero().flatten().tolist()]
    else:
        spec["v"] = raw.tolist()
        if not torch.equal(a, b):
            spec["b"] = b.flatten().tolist()
    return spec


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":")) + "\n", encoding="utf-8")


@torch.inference_mode()
def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    a, b = forward(False), forward(True)
    write(out / "labels.json", LABELS)
    for part, tensors in a.items():
        write(out / f"{part}.json", {
            key: encode(x, b[part][key], sparse=key in ("k", "w"))
            for key, x in tensors.items()
        })


if __name__ == "__main__":
    generate(OUT)
