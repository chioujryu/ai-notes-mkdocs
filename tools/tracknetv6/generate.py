"""Rebuild the small, static lesson dataset and numeric plots from scratch."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from book import Book
from court import CENTERS, frames
from forward import locate, run

ASSETS = Path(__file__).resolve().parents[2]/'docs/vision/tasks/assets/tracknetv6'


def colorize(a, low, high, signed=False):
    # Explicit RGB palette, shared by images being compared.
    colors = [[36,95,173],[245,249,252],[193,74,16]] if signed else [
        [14,33,58],[18,91,132],[14,162,145],[247,205,61],[255,252,222]]
    t = np.clip((a-low)/(high-low),0.,1.)
    knots = np.linspace(0,1,len(colors))
    return np.stack([np.interp(t,knots,c) for c in np.array(colors).T[::-1]],-1).round().astype('uint8')


def main():
    book = Book()
    maps = run(frames(),book)
    print('Detected', [locate(p) for p in maps])
    book.facts.update(detections=[locate(p) for p in maps], centers=CENTERS,
                      torch=str(torch.__version__), cv2=cv2.__version__)
    for j,plane in enumerate(maps,1):
        book.maps['heat'+str(j)] = plane
    peaks = {prefix:max(float(x.max()) for k,x in book.maps.items() if k.startswith(prefix))
             for prefix in ('stage','gate')}
    scales = {}
    for name,a in book.maps.items():
        if name.startswith('frame'):
            image = a
        else:
            signed = name.endswith(('LH','HL','HH'))
            low, high = 0, float(a.max())
            if signed:
                high = float(np.abs(a).max())
                low = -high
            elif name.startswith('heat'):
                high = 1
            elif name.startswith(('stage','gate')):
                high = peaks[name[:-1]]
            scales[name] = [low,high]
            image = colorize(a,low,high,signed)
        if not cv2.imwrite(str(ASSETS/(name+'.png')),image):
            raise OSError(name)
    data = dict(chapters=book.chapters, facts=book.facts, scales=scales)
    (ASSETS/'trace.json').write_text(json.dumps(data, ensure_ascii=False, allow_nan=False,
                                               separators=(',',':'))+'\n', encoding='utf8')
    print('Chapters', {k:len(v) for k,v in book.chapters.items()})


if __name__ == '__main__':
    main()
