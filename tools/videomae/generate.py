"""Generate the standalone workbook, frame sheets and statistics for the HTML page."""
import json
import cv2
import numpy as np
import torch

from clip import SITE, read_clip, sprite, tube_mask
from forward import run, load_weights


def unpack(values):
    return values.reshape(8,14,14,2,16,16,-1).permute(0,3,1,4,2,5,6).reshape(16,224,224,-1)


def write(name, data):
    path = SITE/'data'/f'{name}.json'
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',',':'))+'\n',
                    encoding='utf8', newline='\n')


@torch.inference_mode()
def main():
    rgb, meta = read_clip()
    result = run(rgb, load_weights())
    pred, target = result['pred'], result['target']
    mask = tube_mask()
    # Target statistics are used here only, after prediction and scoring.
    patches = torch.zeros(1568,512,3)
    patches[mask] = (pred.view(1,1408,512,3)*result['sd'] + result['avg'])[0]
    restored = (unpack(patches)*255).round().clamp(0,255).byte().numpy()
    seen = unpack(~mask[:,None].expand(-1,512)).squeeze(-1).numpy()
    restored[seen] = rgb[seen]
    error = torch.zeros(1568,512)
    error[mask] = (pred-target).square().view(1408,512,3).mean(-1)
    limit = 2
    intensity = (unpack(error).squeeze(-1).clamp(0,limit)*255/limit).round().byte().numpy()
    colors = cv2.applyColorMap(intensity.reshape(-1,224), cv2.COLORMAP_INFERNO)
    heat = cv2.cvtColor(colors, cv2.COLOR_BGR2RGB).reshape(rgb.shape)
    heat[seen] = 0
    (SITE/'data').mkdir(parents=True,exist_ok=True)
    sprite('frames.png',rgb)
    sprite('restored.png',restored)
    sprite('error.png',heat)
    for name, chapter in result['chapters'].items():
        write(name,chapter)
    meta.update(errorMax=limit,mse=result['mse'].item(), pred=pred[0,607,384:387].tolist(),
                target=target[0,607,384:387].tolist(), point=error[678,128].item())
    write('meta',meta)
    print(meta)


if __name__ == '__main__':
    main()
