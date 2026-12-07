"""LaMa on crops around the holes instead of the whole picture.

A full 1440x2560 picture needs about 1 GB per LaMa activation and fails on a busy 16 GB laptop; the holes
(people, vehicles) cover a small part of the frame, so each group of holes is filled in its own crop with
generous context around it. Outside the holes the picture is untouched.
"""
import numpy as np, cv2
from PIL import Image

MAX_SIDE = 1100          # crops larger than this are filled at reduced size and scaled back


def fill(lama, rgb, hole, pad_frac=0.6, pad_min=96):
    """rgb: HxWx3 uint8 (RGB); hole: HxW uint8 (255 = fill). Returns the filled RGB picture."""
    H, W = hole.shape
    out = rgb.copy()
    n, lab, stats, _ = cv2.connectedComponentsWithStats((hole > 0).astype(np.uint8), 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        p = max(pad_min, int(pad_frac * max(w, h)))
        boxes.append([max(0, x - p), max(0, y - p), min(W, x + w + p), min(H, y + h + p)])
    merged = True                       # merge overlapping crops so neighbours are filled together
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    boxes.pop(j)
                    merged = True
                    break
            if merged:
                break
    for x0, y0, x1, y1 in boxes:
        crop, m = out[y0:y1, x0:x1], hole[y0:y1, x0:x1]
        h, w = m.shape
        s = min(1.0, MAX_SIDE / max(h, w))
        ci = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
        mi = cv2.resize(m, (ci.shape[1], ci.shape[0]), interpolation=cv2.INTER_NEAREST) if s < 1 else m
        r = np.array(lama(Image.fromarray(ci), Image.fromarray(mi)))[:ci.shape[0], :ci.shape[1]]
        if s < 1:
            r = cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC)
        sel = m > 0
        out[y0:y1, x0:x1][sel] = r[sel]
    return out
