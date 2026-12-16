"""Two charging docks. All arrays passed between functions are RGB."""

import cv2
import numpy as np
import torch


MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def _edge(x, y, width, height, radius):
    """Signed distance from a rounded rectangle, in source pixels."""
    dx = np.abs(x) - width / 2 + radius
    dy = np.abs(y) - height / 2 + radius
    return np.hypot(dx.clip(min=0), dy.clip(min=0)) + np.minimum(np.maximum(dx, dy), 0) - radius


def _coat(rgb, distance, color, light=0):
    alpha = np.clip(0.5 - distance, 0, 1)[..., None]
    rgb += alpha * (np.asarray(color) + np.asarray(light)[..., None] - rgb)


def _dock(lamp, label):
    # This local canvas is identical on both sides, including reflections.
    # Apart from the engraving, swapping the LED swaps every affected pixel.
    y, x = np.ogrid[-238:210, -148:148]
    base = _edge(x, y + 17, 244, 314, 42)
    mask = (0.5 - base).clip(0, 1)
    rgb = np.zeros((*mask.shape, 3), dtype=np.float32)
    rim = 26 * np.exp(-((x + 100) / 13)**2) - 21 * (x / 122)**6 - 14 * x / 122
    _coat(rgb, base - 1, (40, 47, 55), rim)
    _coat(rgb, _edge(x, y + 21, 244, 310, 42), (159, 171, 182), rim - y / 10)
    _coat(rgb, _edge(x, y + 23, 244, 308, 42), (202, 210, 219), rim - y / 8)
    # Recessed gloss panel. The core is flat, so a whole patch can be read.
    _coat(rgb, _edge(x, y + 2, 244, 108, 30), (88, 101, 114), rim)
    _coat(rgb, _edge(x, y + 3, 244, 105, 30), (25, 33, 45), rim * .45 - y / 6)
    d = _edge(x, y, 126, 34, 17)
    glow = np.maximum(1 - d.clip(min=0) / 21, 0) ** 2
    rgb += glow[..., None] * np.asarray(lamp) * .34
    _coat(rgb, d, lamp, 35 * np.exp(-((y + 14) / 2)**2))
    # Satin top, rubberized charging pad and engraved alignment ring.
    top = _edge(x, y + 102, 244, 148, 42)
    _coat(rgb, top - 2, (147, 159, 170), rim)
    _coat(rgb, top, (241, 246, 249), -x / 14)
    _coat(rgb, top + 3, (222, 228, 234), -x / 10 - (y + 100) / 9)
    circle = np.hypot(x, (y + 103) * 1.6)
    _coat(rgb, circle - 89, (166, 180, 192))
    _coat(rgb, circle - 87, (47, 58, 69), -x / 10 - (y + 100) / 10)
    _coat(rgb, circle - 79, (74, 87, 100), -x / 8 - (y + 100) / 8)
    _coat(rgb, np.abs(circle - 59) - 1.7, (169, 183, 196))
    # USB-C socket, rubber tongue and edge glint.
    _coat(rgb, _edge(x, y - 81, 48, 19, 9), (235, 240, 245))
    _coat(rgb, _edge(x, y - 80, 47, 18, 9), (92, 101, 112))
    _coat(rgb, _edge(x, y - 80, 43, 14, 7), (22, 30, 38))
    _coat(rgb, _edge(x, y - 80, 31, 3, 1.5), (123, 136, 149))
    rgb = rgb.round().clip(0, 255).astype(np.uint8)
    bolt = np.array([[154, 114], [128, 138], [145, 138], [139, 156],
                     [168, 131], [151, 131]], np.int32)
    cv2.fillPoly(rgb, [bolt], (243, 247, 250), cv2.LINE_AA)
    cv2.putText(rgb, label, (60, 326), cv2.FONT_HERSHEY_DUPLEX, .54,
                (62, 75, 87), 1, cv2.LINE_AA)
    for i in range(5):
        cv2.line(rgb, (212 + 5*i, 313), (212 + 5*i, 323), (101, 115, 129), 2, cv2.LINE_AA)
    return rgb, mask


def render(swap=False):
    """Render a 672 × 448 desk scene, varying only the two status lamps."""
    y, x = np.ogrid[:448, :672]
    grain = np.random.default_rng(2023).normal(0, 1.2, (448, 672))
    light = 14 - x * .041 - y * .021 + grain
    light -= 21 * np.clip((x - y * 1.3 - 350) / 80, 0, 1)
    image = (light[..., None] + (219, 215, 207)).astype(np.float32)
    lamps = [(246, 53, 53), (27, 219, 121)]
    if swap:
        lamps.reverse()
    for i, center in enumerate((182, 490)):
        dx = x - center
        # Soft ambient and cast shadows on the desk, then the power cable.
        for offset, spread, opacity in [(8, 5, .31), (19, 17, .22), (36, 30, .13)]:
            d = _edge(dx - offset / 2, y - 221 - offset, 240, 310, 42)
            image *= (1 - opacity * np.exp(-np.maximum(d, 0) ** 2 / (2 * spread**2)))[..., None]
        cable = dx + (1 - 2*i) * 13 * (np.maximum(64 - y, 0) / 64)**2
        _coat(image, np.maximum(abs(cable) - 7, y - 92), (69, 81, 91),
              15 * np.exp(-((cable + 3) / 2)**2) - 28 * (cable / 7)**2)
        dock, mask = _dock(lamps[i], f"0{i + 1}")
        area = image[:, center-148:center+148]
        area += mask[..., None] * (dock - area)
    return image.round().clip(0, 255).astype(np.uint8)


def preprocess(rgb):
    """Pad to square, resize in uint8 with antialiased bicubic, normalize.

    The square turns CLIP's center crop into a no-op. Resize with PyTorch's
    Pillow-compatible antialias filter to keep the generator self-contained.
    """
    height, width, _ = rgb.shape
    side = max(height, width)
    padded = np.empty((side, side, 3), dtype=np.uint8)
    padded[:] = [int(v * 255) for v in MEAN]
    top, left = (side - height) // 2, (side - width) // 2
    padded[top:top + height, left:left + width] = rgb
    batch = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0)
    small = torch.nn.functional.interpolate(
        batch, size=(336, 336), mode="bicubic", align_corners=False, antialias=True
    )
    mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    normalized = (small.float() / 255 - mean) / std
    return padded, small[0].permute(1, 2, 0).contiguous().numpy(), normalized.contiguous()
