"""Crop the user's photo to 9:16 and set up a project folder.

    python scripts/prep.py photo.jpg build/<name> [--x 0.5] [--y 0.5]

--x / --y: where the crop sits (0 = left/top edge, 1 = right/bottom edge, 0.5 = centre).
Writes build/<name>/src.png (the 9:16 crop at full resolution, at most 1632x2912) and
build/<name>/crop_check.jpg (the source with the crop drawn on it).
"""
import os, sys, argparse
import numpy as np, cv2

MAX_W, MAX_H = 1632, 2912


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('photo')
    ap.add_argument('out')
    ap.add_argument('--x', type=float, default=0.5)
    ap.add_argument('--y', type=float, default=0.5)
    a = ap.parse_args()
    im = cv2.imread(a.photo, cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit('cannot read ' + a.photo)
    H, W = im.shape[:2]
    if W * 16 > H * 9:            # too wide: crop the sides
        cw, ch = int(round(H * 9 / 16)), H
    else:                         # too tall: crop top and bottom
        cw, ch = W, int(round(W * 16 / 9))
    x0 = int(round((W - cw) * min(max(a.x, 0), 1)))
    y0 = int(round((H - ch) * min(max(a.y, 0), 1)))
    crop = im[y0:y0 + ch, x0:x0 + cw]
    if ch > MAX_H:
        crop = cv2.resize(crop, (MAX_W, MAX_H), interpolation=cv2.INTER_AREA)
    os.makedirs(a.out, exist_ok=True)
    cv2.imwrite(os.path.join(a.out, 'src.png'), crop)
    chk = im.copy()
    shade = np.zeros_like(chk)
    chk = cv2.addWeighted(chk, 0.45, shade, 0.55, 0)
    chk[y0:y0 + ch, x0:x0 + cw] = im[y0:y0 + ch, x0:x0 + cw]
    cv2.rectangle(chk, (x0, y0), (x0 + cw - 1, y0 + ch - 1), (0, 220, 255), max(3, W // 300))
    s = 900 / max(H, W)
    cv2.imwrite(os.path.join(a.out, 'crop_check.jpg'), cv2.resize(chk, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    lo = crop.shape[0] < 1920
    print('source %dx%d -> crop %dx%d at (%d, %d)%s' % (W, H, crop.shape[1], crop.shape[0], x0, y0,
          '  WARNING: under 1080x1920, close-ups in 3D will look soft' if lo else ''))


if __name__ == '__main__':
    main()
