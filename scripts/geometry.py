"""Read the photo as a street in 3D: a first guess at the camera, then a picture to check it.

    python scripts/geometry.py build/<name> [--vp X,Y] [--base-l Y] [--base-r Y] [--far-v Y] [--cam-h M] [--f0 PX]

The 3D phase treats the photo as a pinhole camera looking down a street: the road is the floor,
the two building fronts are walls, the far end is a back wall. Five numbers describe it (all in the
1080x1920 frame of build/<name>/image.png):

  vp      where the street vanishes (lines along the street meet there); its height is the horizon
  base_l  height where the left building fronts meet the ground, at the left frame edge (x = 0)
  base_r  the same on the right edge (x = 1080)
  far_v   the far end of the street that is kept in 3D (about 80 m away); beyond it is painted on a back wall
  cam_h   camera height in metres (from the people: a person is about 1.65 m tall)

Without flags it guesses: vp from the straight lines of the photo, cam_h from the people,
base_l / base_r just outside the outermost feet, far_v at 80 m. Any flag overrides one guess and
keeps the others. Writes build/<name>/geometry.json and build/<name>/geo_check.jpg: look at the
picture and fix what is off (see AGENTS.md, "Check the geometry").
"""
import os, sys, json, math, argparse
import numpy as np, cv2

W, H = 1080, 1920
CX, CY = 540.0, 960.0
PERSON_M = 1.65
FAR_M = 80.0


def lines(gray):
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        seg = lsd.detect(gray)[0]
        seg = np.zeros((0, 4), np.float32) if seg is None else seg.reshape(-1, 4)
    except Exception:
        e = cv2.Canny(gray, 60, 160)
        seg = cv2.HoughLinesP(e, 1, np.pi / 360, 60, minLineLength=40, maxLineGap=4)
        seg = np.zeros((0, 4), np.float32) if seg is None else seg.reshape(-1, 4).astype(np.float32)
    d = seg[:, 2:] - seg[:, :2]
    ln = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
    keep = (ln > 35) & (ang > 8) & (ang < 75)          # receding lines: not vertical, not flat
    return seg[keep], ln[keep]


def vanishing_point(seg, ln, rng=np.random.default_rng(0)):
    if len(seg) < 4:
        return np.array([CX, CY * 0.95]), np.zeros(len(seg), bool)
    p, q = seg[:, :2].astype(np.float64), seg[:, 2:].astype(np.float64)
    hom = np.cross(np.c_[p, np.ones(len(p))], np.c_[q, np.ones(len(q))])     # line through p and q
    mid, dirv = (p + q) / 2, (q - p) / ln[:, None]
    wts = ln / ln.max()
    best, best_s = None, -1
    prob = wts / wts.sum()
    for _ in range(3000):
        i, j = rng.choice(len(seg), 2, replace=False, p=prob)
        v = np.cross(hom[i], hom[j])
        if abs(v[2]) < 1e-9:
            continue
        v = v[:2] / v[2]
        if not (0 <= v[0] <= W and 0.15 * H <= v[1] <= 0.85 * H):
            continue
        to = v - mid
        to /= np.linalg.norm(to, axis=1, keepdims=True) + 1e-9
        cosang = np.abs((to * dirv).sum(1))
        inl = cosang > math.cos(math.radians(1.5))
        s = (wts * inl).sum()
        if s > best_s:
            best, best_s, best_in = v, s, inl
    # refine: least squares on the inliers (distance of the point to each line, weighted by length)
    A = hom[best_in, :2]
    b = -hom[best_in, 2]
    nrm = np.linalg.norm(A, axis=1)
    Wt = wts[best_in] / nrm
    sol = np.linalg.lstsq(A * Wt[:, None], b * Wt, rcond=None)[0]
    if np.linalg.norm(sol - best) < 60:
        best = sol
    return best, best_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('--vp')
    ap.add_argument('--base-l', type=float)
    ap.add_argument('--base-r', type=float)
    ap.add_argument('--far-v', type=float)
    ap.add_argument('--cam-h', type=float)
    ap.add_argument('--f0', type=float, default=None)
    a = ap.parse_args()
    img = cv2.imread(os.path.join(a.work, 'image.png'))
    meta = json.load(open(os.path.join(a.work, 'sprites.json')))
    gpath = os.path.join(a.work, 'geometry.json')
    old = json.load(open(gpath)) if os.path.exists(gpath) else {}
    f0 = a.f0 or old.get('f0', 1037.0)

    seg, ln = lines(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if a.vp:
        vp = np.array([float(t) for t in a.vp.split(',')])
        inl = np.zeros(len(seg), bool)
    elif 'vp' in old and not os.environ.get('SQUEEZE_REGUESS'):
        vp, inl = np.array(old['vp'], float), np.zeros(len(seg), bool)
    else:
        vp, inl = vanishing_point(seg, ln)
    hz = vp[1]

    people = [s for s in meta['sprites'] if s['kinds'] == ['person'] and s['foot'][1] > hz + 5
              and s['box'][0] > 2 and s['box'][2] < W - 2 and s['box'][1] > 2]
    est = [PERSON_M * (s['foot'][1] - hz) / max(s['h'], 1) for s in people]
    cam_h = a.cam_h or old.get('cam_h_set') or (float(np.clip(np.median(est), 1.2, 30.0)) if est else 1.6)

    # base lines: just outside the outermost feet on each side (the street floor holds every foot)
    feet = [s['foot'] for s in meta['sprites'] if s['foot'][1] > hz + 5]
    def edge_y(side):
        ys = []
        for u, v in feet:
            if side == 'l' and u < vp[0] - 4:
                ys.append(hz + (v - hz) * (vp[0] - 0) / (vp[0] - u))
            if side == 'r' and u > vp[0] + 4:
                ys.append(hz + (v - hz) * (W - vp[0]) / (u - vp[0]))
        if not ys:
            return hz + 0.45 * (H - hz)
        return hz + 0.9 * (min(ys) - hz)                  # 10 % wider than the outermost foot
    bl = a.base_l if a.base_l is not None else old.get('base_l', [0, edge_y('l')])[1] if 'base_l' in old and not a.vp else edge_y('l')
    br = a.base_r if a.base_r is not None else old.get('base_r', [W, edge_y('r')])[1] if 'base_r' in old and not a.vp else edge_y('r')
    pitch = math.atan2(hz - CY, f0)                       # + = horizon below centre (looking up)
    fv = a.far_v if a.far_v is not None else CY + f0 * math.tan(pitch + math.atan(cam_h / FAR_M))
    fv = max(fv, hz + 3)

    geo = dict(old)
    geo.update(vp=[round(float(vp[0]), 1), round(float(vp[1]), 1)], base_l=[0, round(float(bl), 1)],
               base_r=[W, round(float(br), 1)], far_v=round(float(fv), 1), cam_h=round(float(cam_h), 2), f0=f0)
    if a.cam_h:
        geo['cam_h_set'] = a.cam_h
    json.dump(geo, open(gpath, 'w'), indent=1)

    # the picture to check
    chk = (img.astype(np.float32) * 0.55).astype(np.uint8)
    for (x0, y0, x1, y1), ok in zip(seg, inl):
        cv2.line(chk, (int(x0), int(y0)), (int(x1), int(y1)), (80, 200, 255) if ok else (90, 90, 90), 1, cv2.LINE_AA)
    V = (int(vp[0]), int(vp[1]))
    cv2.line(chk, (0, V[1]), (W, V[1]), (255, 255, 0), 1, cv2.LINE_AA)                       # horizon
    cv2.line(chk, V, (0, int(bl)), (0, 255, 0), 3, cv2.LINE_AA)                              # left base
    cv2.line(chk, V, (W, int(br)), (0, 255, 0), 3, cv2.LINE_AA)                              # right base
    cv2.line(chk, (0, int(fv)), (W, int(fv)), (255, 0, 255), 2, cv2.LINE_AA)                 # far end
    cv2.circle(chk, V, 9, (0, 0, 255), -1)
    for s, e in zip(people, est):
        X0, Y0, X1, Y1 = s['box']
        cv2.rectangle(chk, (X0, Y0), (X1, Y1), (255, 160, 60), 1)
        cv2.putText(chk, '%.1f' % e, (X0, Y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 60), 1, cv2.LINE_AA)
    for t, y, c in (('horizon / vp', V[1] - 8, (255, 255, 0)), ('far end %.0f m' % FAR_M, int(fv) - 8, (255, 0, 255))):
        cv2.putText(chk, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2, cv2.LINE_AA)
    cv2.putText(chk, 'cam %.1f m   green = where the building fronts meet the ground' % cam_h, (12, H - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.work, 'geo_check.jpg'), cv2.resize(chk, (540, 960), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(json.dumps({k: geo[k] for k in ('vp', 'base_l', 'base_r', 'far_v', 'cam_h')}),
          '| people used for the height: %d (per-person camera heights %s)' % (len(est), np.round(sorted(est), 1).tolist()[:12]))


if __name__ == '__main__':
    main()
