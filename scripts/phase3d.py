"""Camera path of the 3D phase: the street lies down, becomes a line, opens into depth, stands back up.

    python scripts/phase3d.py work3d renders/p3d [--step 6] [--scale 0.5]

Keyframes are in orbit coordinates around a pivot on the ground (yaw phi, horizontal distance,
height) plus a look-at target, so moves between them are arcs, not straight lines.
"""
import os, sys, json, math, argparse
import numpy as np, cv2
import street3d as S

T0 = S.C0.C + S.C0.F * 30.0                      # what the photo camera looks at

# name: (phi deg, dist, height, target, pivot, focal); camera = pivot + (sin phi * dist, height, -cos phi * dist)
KEYS = {
    'photo':  (0.0, 28.0, S.CAM_H, T0, np.array([0.0, 0.0, 28.0]), S.F0),
    'line':   (0.0, 28.0, 0.06, np.array([T0[0], 0.06, 30.0]), np.array([0.0, 0.0, 28.0]), S.F0),
    'reveal': (-28.0, 18.0, 5.5, np.array([-1.5, 0.6, 20.0]), np.array([-1.0, 0.0, 20.0]), S.F0 * 1.25),
    'drift':  (-56.0, 12.5, 2.0, np.array([-3.5, 1.0, 18.5]), np.array([-2.5, 0.0, 18.0]), S.F0 * 1.3),
}
_GEO = os.environ.get('SQUEEZE_GEO')
if _GEO and os.path.exists(_GEO):
    for _k, _v in json.load(open(_GEO)).get('keys', {}).items():
        KEYS[_k] = (_v[0], _v[1], _v[2], np.array(_v[3], float), np.array(_v[4], float), S.F0 * _v[5])
# The reveal and drift keys were set on the Tokyo street, around its crowd (median foot at X -3.7, Z 20.3 m).
# For another photo they move with that photo's crowd, so the camera swings round the people, not empty floor.
CROWD_REF = np.array([-3.7, 0.0, 20.3])
if _GEO and os.path.exists(_GEO) and os.environ.get('SQUEEZE_FOLLOW_CROWD', '1') == '1':
    _sj = os.path.join(os.path.dirname(_GEO), 'sprites.json')
    if os.path.exists(_sj):
        _feet = []
        for _s in json.load(open(_sj))['sprites']:
            _P = S.hit_plane(S.C0, _s['foot'][0], _s['foot'][1], 1, 0.0)[0]
            if 2.0 < _P[2] < 79.0:
                _feet.append(_P)
        if len(_feet) >= 3:
            _c = np.median(np.array(_feet), 0)
            _off = np.array([_c[0], 0.0, _c[2]]) - CROWD_REF
            if np.linalg.norm(_off) > 0.5:
                for _k in ('reveal', 'drift'):
                    _v = KEYS[_k]
                    KEYS[_k] = (_v[0], _v[1], _v[2], _v[3] + _off, _v[4] + _off, _v[5])
# (start, end, from, via, to, fold_from, fold_to, sky_from, sky_to) in phase seconds;
# 'via' is the control point of a quadratic Bezier, so the camera sweeps through it without stopping
PHASE = 8.0
SEG = [
    (0.0, 2.0, 'photo', None, 'line', 0.0, 1.0, 1.0, 0.0),
    (2.0, 2.2, 'line', None, 'line', 1.0, 1.0, 0.0, 0.0),
    (2.2, 5.5, 'line', 'reveal', 'drift', 1.0, 1.0, 0.0, 0.0),
    (5.5, 8.0, 'drift', None, 'photo', 1.0, 0.0, 0.0, 1.0),
]


def sease(u, p):
    u = min(max(u, 0.0), 1.0)
    return 0.5 * (2 * u) ** p if u < 0.5 else 1 - 0.5 * (2 - 2 * u) ** p


def smooth(u):          # S-curves, steeper than smoothstep for a more expressive move
    return sease(u, 2.6)


def smoother(u):
    return sease(u, 3.5)


def cam_at(phi, dist, hgt, tgt, pivot, f=S.F0):
    p = math.radians(phi)
    pos = np.array([pivot[0] + math.sin(p) * dist, hgt, pivot[2] - math.cos(p) * dist])
    return S.Cam(pos, tgt - pos, f)


def mix(A, B, C, e):
    """per-field quadratic Bezier (C None: linear) of two or three keys"""
    out = []
    for i in range(len(A)):
        if C is None:
            out.append(A[i] + (B[i] - A[i]) * e)
        else:
            out.append((1 - e) ** 2 * A[i] + 2 * e * (1 - e) * B[i] + e * e * C[i])
    return out


def state(t):
    """phase time -> (camera, fold, sky_keep, label); see state_full for depth of field"""
    cam, fold, sky, lab, _, _ = state_full(t)
    return cam, fold, sky, lab


DOF_ON = (2.5, 3.7)      # depth of field fades in while the line opens up ...
DOF_OFF = (5.6, 6.8)     # ... and out while the camera climbs back


def state_full(t):
    """phase time -> (camera, fold, sky_keep, label, dof 0..1, focus point)"""
    cam, fold, sky, lab = _state(t)
    dof = smooth((t - DOF_ON[0]) / (DOF_ON[1] - DOF_ON[0])) * (1 - smooth((t - DOF_OFF[0]) / (DOF_OFF[1] - DOF_OFF[0])))
    focus = cam.C + cam.F * 15.0
    return cam, fold, sky, lab, dof, focus


_PTS = None


def screen_motion(t, dt, pts):
    """90th percentile on-screen travel (px) of points between t and t + dt"""
    a, b = _state(t)[0], _state(t + dt)[0]
    pa, pb = a.to_cam(pts), b.to_cam(pts)
    ok = (pa[:, 2] > 0.5) & (pb[:, 2] > 0.5)
    if not ok.any():
        return 0.0
    ua, ub = a.project_cam(pa[ok]), b.project_cam(pb[ok])
    inside = (ua[:, 0] > 0) & (ua[:, 0] < S.W) & (ua[:, 1] > 0) & (ua[:, 1] < S.H)
    if not inside.any():
        return 0.0
    return float(np.percentile(np.linalg.norm(ub - ua, axis=1)[inside], 90))


def _state(t):
    for a, b, k0, kv, k1, f0, f1, s0, s1 in SEG:
        if t <= b or b == PHASE:
            u = min(max((t - a) / (b - a), 0.0), 1.0)
            if k0 == 'photo' and u <= 0 or k1 == 'photo' and u >= 1:
                return S.C0, 0.0, 1.0, 'photo'
            if kv is None:
                e = smoother(u)
                phi, dist, hgt, tgt, piv, foc = mix(KEYS[k0], KEYS[k1], None, e)
            else:
                e = smooth(u)
                phi, dist, hgt, tgt, piv, foc = mix(KEYS[k0], KEYS[kv], KEYS[k1], e)
            if k0 == 'photo':          # descend; the walls fold a little ahead of the camera
                fold = f0 + (f1 - f0) * smooth(min(1, u * 1.15))
            elif k1 == 'photo':        # return; the walls stand up in the second half
                fold = f0 + (f1 - f0) * smooth((u - 0.25) / 0.75)
            else:
                fold = f1
            sky = s0 + (s1 - s0) * (smooth(u / 0.5) if s1 < s0 else smooth((u - 0.6) / 0.4))
            cam = cam_at(phi, dist, hgt, tgt, piv, foc)
            return cam, fold, sky, '%s>%s' % (k0, k1)
    return S.C0, 0.0, 1.0, 'photo'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('out')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--scale', type=float, default=1.0)
    args = ap.parse_args()
    sc = S.build(args.work)
    os.makedirs(args.out, exist_ok=True)
    n = int(round(PHASE * args.fps))
    for i in range(0, n + 1, args.step):
        cam, fold, sky, lab, dof, focus = state_full(i / args.fps)
        im = S.render(sc, cam, fold, sky, dof, focus)
        if args.scale != 1:
            im = cv2.resize(im, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(args.out, 'p_%04d.png' % i), im)
        print(i, lab, 'fold %.2f sky %.2f' % (fold, sky), np.round(cam.C, 2), flush=True)


if __name__ == '__main__':
    main()
