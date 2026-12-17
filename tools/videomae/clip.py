"""The exact training sample and token layout used in the lesson."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / 'docs/video/videomae'
VIDEO = ROOT / '.venv/vmae.ogv'
WEIGHTS = ROOT / '.venv/vmae.safetensors'
MEAN = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1, 1)


def verify(path, algorithm, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, algorithm).hexdigest() != expected:
            raise ValueError(f'Unexpected {algorithm} for {path}')


def read_clip():
    verify(VIDEO, 'sha1', '2222a49cf594530e8fde36b0b121faec5026b579')
    cap = cv2.VideoCapture(str(VIDEO))
    ids = list(range(61, 122, 4))
    frames = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        for i in range(ids[-1]+1):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (1080, 1920):
                raise ValueError(f'Unexpected frame {i}')
            if i in ids:
                square = frame[:, 286:1366]
                small = cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return np.stack(frames), dict(fps=fps, frames=ids, visible=torch.where(~tube_mask()[:196])[0].tolist())


def tube_mask():
    spatial = np.arange(196) >= 20
    np.random.RandomState(42).shuffle(spatial)
    return torch.from_numpy(np.tile(spatial, 8))


def cube_rows(x):
    # B,C,T,H,W -> B,(t h w),(dt dy dx c). Last index moves fastest.
    return x.reshape(-1, 3, 8, 2, 14, 16, 14, 16).permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(-1, 1568, 1536)


def position(width):
    angles = np.arange(1568)[:, None] / np.power(10000., 2*np.arange(width//2) / width)
    return torch.tensor(np.stack([np.sin(angles), np.cos(angles)], -1).reshape(1,1568,width),
                        dtype=torch.float32)


def sprite(name, rgb):
    grid = rgb.reshape(4, 4, 224, 224, 3).transpose(0, 2, 1, 3, 4).reshape(896, 896, 3)
    SITE.mkdir(parents=True, exist_ok=True)
    # OpenCV uses lossless WebP when quality > 100. Check all RGB values.
    bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
    path = str(SITE / (name+'.webp'))
    if not cv2.imwrite(path, bgr, [cv2.IMWRITE_WEBP_QUALITY, 101]):
        raise OSError(name)
    np.testing.assert_array_equal(cv2.imread(path), bgr)
