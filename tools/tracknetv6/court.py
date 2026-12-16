"""Deterministic BGR inputs for a three-frame badminton example, in pixels."""

import cv2
import numpy as np


CENTERS = ((218, 146), (244, 165), (270, 184))  # 512 × 288 model grid
W, H = 1280, 720


def _court():
    # Project a 6.10 m × 13.40 m court. Set the camera pitch so the near
    # service line lands at camera y=421, model y=168, just under frame 2.
    far, near, service = 108, 660, 421
    ratio = 8.68 * (near - service) / (4.72 * (service - far))

    def project(x, z):
        t = z / (z + (13.4 - z) * ratio)
        return round(W/2 + x * 94 * (1 + t * (ratio - 1))), round(far + t * (near - far))

    image = np.full((H, W, 3), (108, 72, 32), np.uint8)

    def line(a, b, color, width=1):
        cv2.line(image, a, b, color, width, cv2.LINE_AA)

    def poly(points, color):
        cv2.fillConvexPoly(image, np.array(points, np.int32), color, cv2.LINE_AA)

    def floor(x0, z0, x1, z1, color):
        poly([project(x0, z0), project(x1, z0), project(x1, z1), project(x0, z1)], color)

    # Dim rows of stadium seats, barriers and lights beyond the far baseline.
    image[:63] = (49, 31, 17)
    for row in range(3):
        y = row * 11
        for x in range(0, W, 18):
            if 10 < x % 216 < 205:
                cv2.rectangle(image, (x, y), (x+14, y+7), (79, 50, 24), -1)
                line((x+2, y), (x+12, y), (109, 76, 42), 2)
    for x in range(-40, W, 170):
        poly([(x, 35), (x+166, 35), (x+166, 61), (x, 61)], (92, 54, 18))
        poly([(x, 35), (x+55, 35), (x+20, 61), (x, 61)], (121, 82, 29))
        line((x+1, 35), (x+165, 35), (203, 177, 109), 2)
        line((x+86, 55), (x+150, 55), (212, 192, 142), 1)

    floor(-3.45, -0.75, 3.45, 13.95, (73, 132, 12))
    for i in range(8):
        x = (i - 4) * 0.8625
        green = 142 if i % 2 == 0 else 138
        floor(x, -0.75, x + 0.8625, 13.95, (89, green, 12))
    for side in (-1, 1):
        floor(side*3.05, 0, side*2.59, 13.4, (87, 133, 9))

    white = (236, 248, 238)
    for z in (0, 0.76, 4.72, 8.68, 12.64, 13.4):
        line(project(-3.05, z), project(3.05, z), white, 2 if z < 6.7 else 3)
    for x in (-3.05, -2.59, 2.59, 3.05):
        line(project(x, 0), project(x, 13.4), white, 4)
    for start, end in ((0, 4.72), (8.68, 13.4)):
        line(project(0, start), project(0, end), white, 4)

    # Net at midcourt. Composite a fine mesh over visible floor markings.
    left, base = project(-3.05, 6.7)
    right = W - left
    top, bottom = base - 154, base - 79
    ink = (30, 23, 10)
    mesh = image.copy()
    cv2.rectangle(mesh, (left, top), (right, bottom), (53, 67, 23), -1)
    for y in range(top, bottom, 5):
        cv2.line(mesh, (left, y), (right, y), ink)
    for x in range(left, right, 5):
        cv2.line(mesh, (x, top), (x, bottom), ink)
    image = cv2.addWeighted(image, 0.58, mesh, 0.42, 0)
    line((left, bottom), (right, bottom), ink, 2)
    line((left, top), (right, top), white, 5)
    for x in (left, right):
        cv2.ellipse(image, (x, base), (18, 5), 0, 0, 360, ink, -1, cv2.LINE_AA)
        line((x, base), (x, top), (71, 54, 30), 10)
        line((x-2, base-3), (x-2, top), (164, 125, 55), 3)
        line((x, top+12), (x, top-3), (36, 189, 255), 10)

    rows, cols = np.ogrid[-1:1:complex(H), -1:1:complex(W)]
    illumination = 1.03 - 0.2 * cols**2 - 0.12 * rows**2
    return np.clip(image * illumination[..., None], 0, 255).astype(np.uint8)


def _shuttle(image, center):
    """Render feathers, cork and a fading trail in the direction of the smash."""
    x, y = center[0] * W / 512, center[1] * H / 288
    roi = np.s_[max(0, int(y)-36):int(y)+36, max(0, int(x)-36):int(x)+36]
    yy, xx = np.mgrid[roi]
    dx, dy = xx - x, yy - y
    # Longitudinal and lateral distance along the image-plane motion vector.
    s = (26 * dx + 19 * dy) / np.hypot(26, 19)
    t = (26 * dy - 19 * dx) / np.hypot(26, 19)
    patch = image[roi].astype(float)

    def paint(alpha, bgr):
        a = np.clip(alpha, 0, 1)[..., None]
        patch[:] = (1 - a) * patch + a * bgr

    paint(0.43 * np.exp(-((s+11)/12)**2 - (t/5.5)**2), (243, 254, 255))
    skirt = np.minimum(7 - 0.23 * s - np.abs(t), np.minimum(s+10, 4-s))
    paint(skirt + 0.5, (251, 255, 255))
    paint(6.5 - np.hypot(s-5, t), (205, 240, 255))
    image[roi] = np.rint(patch).astype(np.uint8)


def frames(centers=CENTERS):
    """Return independent 1280 × 720 BGR frames; None removes the shuttle."""
    background = _court()
    if centers is None:
        return [background.copy() for _ in CENTERS]
    images = []
    for center in centers:
        frame = background.copy()
        _shuttle(frame, center)
        images.append(frame)
    return images
