"""Seam-removal order for content-aware squeezing, both axes.

    python scripts/carve.py work [x|y|xy]

Reads work/image.png (the full frame with people), work/plate.png (people and vehicles removed)
and work/sprites.json; writes work/rank_x.npy and work/rank_y.npy.

rank_x[y, x] = index of the vertical seam that removes pixel (y, x) when the image is narrowed
(horizontal squeeze). rank_y[y, x] = index of the horizontal seam that removes it when the plate
is made shorter (vertical squeeze). Pixels never removed get a huge rank. Any width or height
is then one boolean mask: keep pixels whose rank >= number of seams removed.

Forward energy (Rubinstein et al. 2008) on RGB, plus a protection map added per pixel.
"""
import os, sys, json, time
import numpy as np, cv2
from numba import njit

NEVER = 1 << 30
STEP_X = float(os.environ.get('STEP_X', 6.0))      # stiff vertical seams: signs keep straight edges
STEP_Y = float(os.environ.get('STEP_Y', 0.15))     # (0.6 still bent the signs into waves at the strip)
SIGN_PROTECT = float(os.environ.get('SIGN_PROTECT', 1.0))


@njit(cache=True)
def seam_order(img, prot, nseams, step_cost):
    # step_cost: penalty for a diagonal step; high values make seams stiff (near-straight columns),
    # which keeps vertical sign edges straight
    H, W, C = img.shape
    cur = img.copy()
    cp = prot.copy()
    idx = np.empty((H, W), np.int32)
    for y in range(H):
        for x in range(W):
            idx[y, x] = x
    rank = np.full((H, W), NEVER, np.int32)
    M = np.empty((H, W), np.float32)
    back = np.empty((H, W), np.int8)
    w = W
    for s in range(nseams):
        # first row: plain forward cost of closing the gap
        for x in range(w):
            xl = x - 1 if x > 0 else x
            xr = x + 1 if x < w - 1 else x
            cu = 0.0
            for c in range(C):
                cu += abs(cur[0, xr, c] - cur[0, xl, c])
            M[0, x] = cu + cp[0, x]
        for y in range(1, H):
            for x in range(w):
                xl = x - 1 if x > 0 else x
                xr = x + 1 if x < w - 1 else x
                cu = 0.0
                cl = 0.0
                cr = 0.0
                for c in range(C):
                    d = abs(cur[y, xr, c] - cur[y, xl, c])
                    cu += d
                    cl += abs(cur[y - 1, x, c] - cur[y, xl, c])
                    cr += abs(cur[y - 1, x, c] - cur[y, xr, c])
                best = M[y - 1, x] + cu
                b = 0
                if x > 0:
                    v = M[y - 1, x - 1] + cu + cl + step_cost
                    if v < best:
                        best = v
                        b = -1
                if x < w - 1:
                    v = M[y - 1, x + 1] + cu + cr + step_cost
                    if v < best:
                        best = v
                        b = 1
                M[y, x] = best + cp[y, x]
                back[y, x] = b
        x = 0
        best = M[H - 1, 0]
        for xx in range(1, w):
            if M[H - 1, xx] < best:
                best = M[H - 1, xx]
                x = xx
        for y in range(H - 1, -1, -1):
            step = back[y, x]
            rank[y, idx[y, x]] = s
            for xx in range(x, w - 1):
                for c in range(C):
                    cur[y, xx, c] = cur[y, xx + 1, c]
                cp[y, xx] = cp[y, xx + 1]
                idx[y, xx] = idx[y, xx + 1]
            if y > 0:
                x += step
        w -= 1
    return rank


def saturation(rgb):
    mx, mn = rgb.max(2), rgb.min(2)
    return (mx - mn) / np.maximum(mx, 1e-3)


def main(work, axes='xy', min_w=140, min_h=4):
    img = cv2.cvtColor(cv2.imread(os.path.join(work, 'image.png')), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    plate = cv2.cvtColor(cv2.imread(os.path.join(work, 'plate.png')), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    meta = json.load(open(os.path.join(work, 'sprites.json')))
    H, W, _ = img.shape
    if 'x' in axes:
        carve_x(work, img, W, min_w)
    if 'y' in axes:
        carve_y(work, plate, meta, H, W, min_h)


def carve_x(work, img, W, min_w):
    # horizontal squeeze: protect the signboards (saturated, high-detail columns of colour)
    sat = saturation(img)
    sat = cv2.GaussianBlur(sat, (0, 0), 2)
    prot_x = (np.clip((sat - 0.25) / 0.5, 0, 1) ** 1.5 * SIGN_PROTECT).astype(np.float32)
    t = time.time()
    rank_x = seam_order(img, prot_x, W - min_w, STEP_X)
    print('rank_x', W - min_w, 'seams %.1fs' % (time.time() - t))
    np.save(os.path.join(work, 'rank_x.npy'), rank_x)


def carve_y(work, plate, meta, H, W, min_h):
    # vertical squeeze on the plate: the last rows to survive are the ground line the figures stand on
    yg = meta['ground_y']
    rows = np.arange(H, dtype=np.float32)
    band = np.exp(-0.5 * ((rows - yg) / meta.get('ground_sigma', 10.0)) ** 2) * 6.0
    prot_y = np.repeat(band[:, None], W, 1).astype(np.float32)
    t = time.time()
    rT = seam_order(np.ascontiguousarray(plate.transpose(1, 0, 2)), np.ascontiguousarray(prot_y.T), H - min_h, STEP_Y)
    rank_y = np.ascontiguousarray(rT.T)
    print('rank_y', H - min_h, 'seams %.1fs' % (time.time() - t))
    np.save(os.path.join(work, 'rank_y.npy'), rank_y)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'work', sys.argv[2] if len(sys.argv) > 2 else 'xy')
