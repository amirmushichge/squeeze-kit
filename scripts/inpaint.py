"""Clean plate for the 3D street: LaMa fills the ground and facades behind every cut-out.

    python scripts/inpaint.py work3d

Reads work3d/image.png and the sprites; writes work3d/plate_lama.png. Outside the holes the
plate is the untouched image, so from the original camera the street looks exactly like the photo.
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image
from simple_lama_inpainting import SimpleLama
import lama_tiles


def main(work):
    im = cv2.imread(os.path.join(work, 'image.png'))
    H, W = im.shape[:2]
    meta = json.load(open(os.path.join(work, 'sprites.json')))
    hole = np.zeros((H, W), np.uint8)
    for s in meta['sprites']:
        X0, Y0, X1, Y1 = s['box']
        a = cv2.imread(os.path.join(work, 'sprites', '%02d.png' % s['id']), cv2.IMREAD_UNCHANGED)[..., 3]
        hole[Y0:Y1, X0:X1] = np.maximum(hole[Y0:Y1, X0:X1], (a > 0).astype(np.uint8) * 255)
    hole = cv2.dilate(hole, np.ones((9, 9), np.uint8))
    lama = SimpleLama()
    out = lama_tiles.fill(lama, cv2.cvtColor(im, cv2.COLOR_BGR2RGB), hole)       # crops around the holes: low memory
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)[:H, :W]
    m = (cv2.GaussianBlur(hole, (0, 0), 1.5).astype(np.float32) / 255)[..., None]
    plate = (im * (1 - m) + out * m + 0.5).astype(np.uint8)
    cv2.imwrite(os.path.join(work, 'plate_lama.png'), plate)
    cv2.imwrite(os.path.join(work, 'hole.png'), hole)
    print('plate_lama', plate.shape)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'work3d')
