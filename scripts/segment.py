"""Cut people and vehicles out of the source still and make the empty plate.

    python scripts/segment.py src/<image>.png work [ground_y]

ground_y is the source row that the vertical squeeze collapses to (the line the figures stand on).

Writes work/image.png (1080x1920 frame), work/plate.png (figures inpainted away),
work/sprites/NN.png (RGBA cut-outs), work/sprites.json (box, foot point, class),
work/seg_debug.png (overlay for checking).
"""
import os, sys, json
import numpy as np, cv2
from ultralytics import YOLO

W, H = 1080, 1920
CLASSES = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
MIN_H = int(os.environ.get('MIN_H', 64))   # px at 1920: smaller (distant) figures stay in the plate
# (64 for the flat line-up; the 3D street uses 26 so that every detected person stands up)


def main(src, work, ground=None):
    os.makedirs(os.path.join(work, 'sprites'), exist_ok=True)
    im = cv2.imread(src, cv2.IMREAD_COLOR)
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(work, 'image.png'), im)

    model = YOLO(os.environ.get('SQUEEZE_YOLO', 'yolo11x-seg.pt'))   # downloaded by ultralytics on first use
    r = model.predict(im, imgsz=1920, conf=0.2, retina_masks=True, classes=list(CLASSES), verbose=False)[0]
    if r.masks is None:
        raise SystemExit('nothing found')
    masks = r.masks.data.cpu().numpy() > 0.5
    cls = r.boxes.cls.cpu().numpy().astype(int)
    conf = r.boxes.conf.cpu().numpy()
    print('detections', len(cls), {CLASSES[c]: int((cls == c).sum()) for c in set(cls)})

    # riders: a person standing on a bicycle or motorcycle becomes one figure with it
    used = np.zeros(len(cls), bool)
    groups = []
    for i in np.argsort(-masks.sum((1, 2))):
        if used[i]:
            continue
        g = masks[i].copy()
        used[i] = True
        kinds = [CLASSES[cls[i]]]
        if cls[i] in (0, 1, 3):
            want = (1, 3) if cls[i] == 0 else (0,)
            gd = cv2.dilate(g.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            for j in range(len(cls)):
                if not used[j] and cls[j] in want and (gd & masks[j]).sum() > 20:
                    g |= masks[j]
                    used[j] = True
                    kinds.append(CLASSES[cls[j]])
        groups.append((g, kinds, float(conf[i])))

    sprites, union = [], np.zeros((H, W), bool)
    for g, kinds, cf in groups:
        ys, xs = np.nonzero(g)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        side = (x0 <= 1 or x1 >= W - 2) and not os.environ.get("ALLOW_SIDE")
        if y1 - y0 + 1 < MIN_H or side or y1 >= H - 2:
            continue
        g = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        a = cv2.GaussianBlur(g.astype(np.uint8) * 255, (0, 0), 0.7)       # no dilation: no light fringe on cream
        union |= cv2.dilate((a > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        pad = 3
        Y0, Y1, X0, X1 = max(0, y0 - pad), min(H, y1 + pad + 1), max(0, x0 - pad), min(W, x1 + pad + 1)
        rgba = np.dstack([im[Y0:Y1, X0:X1], a[Y0:Y1, X0:X1]])
        k = len(sprites)
        cv2.imwrite(os.path.join(work, 'sprites', '%02d.png' % k), rgba)
        bottom = ys >= y1 - max(2, (y1 - y0) // 20)
        sprites.append(dict(id=k, kinds=kinds, conf=round(cf, 3), box=[int(X0), int(Y0), int(X1), int(Y1)],
                            foot=[int(round(xs[bottom].mean())), int(y1)], h=int(y1 - y0 + 1), area=int(g.sum())))

    hole = union.astype(np.uint8) * 255
    plate = cv2.inpaint(im, hole, 7, cv2.INPAINT_TELEA)
    cv2.imwrite(os.path.join(work, 'plate.png'), plate)

    feet = np.array([s['foot'][1] for s in sprites], float)
    wts = np.array([s['area'] for s in sprites], float)
    o = np.argsort(feet)
    cw = np.cumsum(wts[o]) / wts.sum()
    if ground is None:                       # default: weighted median of the feet
        ground = int(feet[o][np.searchsorted(cw, 0.5)])
    json.dump(dict(size=[W, H], ground_y=int(ground), ground_sigma=6.0, sprites=sprites),
              open(os.path.join(work, 'sprites.json'), 'w'), indent=1)

    dbg = im.copy()
    rng = np.random.default_rng(1)
    for s in sprites:
        col = rng.integers(60, 255, 3).tolist()
        X0, Y0, X1, Y1 = s['box']
        cv2.rectangle(dbg, (X0, Y0), (X1, Y1), col, 2)
        cv2.circle(dbg, tuple(s['foot']), 5, (0, 0, 255), -1)
        cv2.putText(dbg, str(s['id']), (X0, Y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.line(dbg, (0, ground), (W, ground), (255, 0, 255), 2)
    cv2.imwrite(os.path.join(work, 'seg_debug.png'), dbg)
    print('sprites', len(sprites), 'ground_y', ground)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'work', int(sys.argv[3]) if len(sys.argv) > 3 else None)
