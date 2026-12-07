"""High-resolution textures for the 3D street.

    python scripts/hires.py build/NAME/src.png build/NAME

The 1080x1920 frame is a resize of the full-size source photo; when the camera comes close,
textures sampled from 1080 go soft. This writes <dir>/hi/: the source, a LaMa plate at full size
(holes = the 1080 holes scaled up) and the cut-outs re-cut from the source with scaled-up alpha.
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image
from simple_lama_inpainting import SimpleLama
import lama_tiles


def main(src, work):
    hi = cv2.imread(src)
    Hh, Wh = hi.shape[:2]
    lo = cv2.imread(os.path.join(work, 'image.png'))
    H, W = lo.shape[:2]
    sx, sy = Wh / W, Hh / H
    out = os.path.join(work, 'hi')
    os.makedirs(os.path.join(out, 'sprites'), exist_ok=True)
    cv2.imwrite(os.path.join(out, 'image.png'), hi)
    meta = json.load(open(os.path.join(work, 'sprites.json')))

    hole = cv2.imread(os.path.join(work, 'hole.png'), cv2.IMREAD_GRAYSCALE)
    hole_hi = cv2.resize(hole, (Wh, Hh), interpolation=cv2.INTER_NEAREST)
    hole_hi = cv2.dilate(hole_hi, np.ones((5, 5), np.uint8))
    lama = SimpleLama()
    filled = lama_tiles.fill(lama, cv2.cvtColor(hi, cv2.COLOR_BGR2RGB), hole_hi)  # crops around the holes: low memory
    filled = cv2.cvtColor(filled, cv2.COLOR_RGB2BGR)[:Hh, :Wh]
    m = (cv2.GaussianBlur(hole_hi, (0, 0), 2.0).astype(np.float32) / 255)[..., None]
    plate = (hi * (1 - m) + filled * m + 0.5).astype(np.uint8)
    cv2.imwrite(os.path.join(out, 'plate_lama.png'), plate)

    boxes = {}
    for s in meta['sprites']:
        X0, Y0, X1, Y1 = s['box']
        a = cv2.imread(os.path.join(work, 'sprites', '%02d.png' % s['id']), cv2.IMREAD_UNCHANGED)[..., 3]
        # same pixel-centre convention as cv2.resize: x_hi = (x + 0.5) * s - 0.5
        hx0, hy0 = int(np.floor((X0 + 0.5) * sx - 0.5)), int(np.floor((Y0 + 0.5) * sy - 0.5))
        hx1, hy1 = int(np.ceil((X1 + 0.5) * sx - 0.5)), int(np.ceil((Y1 + 0.5) * sy - 0.5))
        hx0, hy0, hx1, hy1 = max(hx0, 0), max(hy0, 0), min(hx1, Wh), min(hy1, Hh)
        # alpha: the 1080 alpha resampled onto the hi-res crop grid
        full = np.zeros((H, W), np.uint8)
        full[Y0:Y1, X0:X1] = a
        xs = (np.arange(hx0, hx1) + 0.5) / sx - 0.5
        ys = (np.arange(hy0, hy1) + 0.5) / sy - 0.5
        mx, my = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
        ah = cv2.remap(full, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rgba = np.dstack([hi[hy0:hy1, hx0:hx1], ah])
        cv2.imwrite(os.path.join(out, 'sprites', '%02d.png' % s['id']), rgba)
        boxes[s['id']] = [hx0, hy0, hx1, hy1]
    json.dump(dict(size=[Wh, Hh], scale=[sx, sy], boxes=boxes), open(os.path.join(out, 'hi.json'), 'w'))
    print('hi-res', Wh, Hh, 'scale %.4f %.4f' % (sx, sy), 'sprites', len(boxes))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'work3d')
