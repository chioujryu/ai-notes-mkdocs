"""Run the lesson offline, export just the images and auditable slices."""
import json
import cv2
from decoder import ROOT, tokenizer, answer
from workbook import Book
from vision import encode
import scene


def main():
    sp = tokenizer()
    out = ROOT/'docs/vlm/generative/llava'
    out.mkdir(parents=True,exist_ok=True)
    for key in ('A','B'):
        rgb = scene.render(swap=key=='B')
        b = Book()
        z = encode(rgb,b)
        answer(z,b,sp,check=True)
        small = scene.preprocess(rgb)[1]
        for suffix,source in [('',rgb),('-336',small)]:
            if not cv2.imwrite(str(out/(key+suffix+'.png')),source[:,:,::-1]):
                raise IOError(key+suffix)
        path = out/(key+'.json')
        path.write_text(json.dumps(dict(chapters=b.chapters, facts=b.facts),ensure_ascii=False,
                                   allow_nan=False,separators=(',',':'))+'\n', encoding='utf8')
        print(key,path.stat().st_size,b.facts['rounds'],b.facts['maxError'],flush=True)


if __name__ == '__main__':
    main()
