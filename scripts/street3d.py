"""The photo as a 3D street ("tour into the picture") and a planar renderer for it.

The still is read as the view of a pinhole camera C0 standing on a footbridge: the road is the
floor (Y = 0), the facades are two walls (X = XL, X = XR), the far end is a back wall (Z = ZF).
Every pixel is the first plane its C0 ray hits, so from C0 the scene is exactly the photo.
People and vehicles are upright cards standing on the floor at their foot points (their real depth).
Walls and the back wall can fold down flat onto the ground like the panels of a pop-up book.

Everything drawn is a plane, so each element is one homography (texture -> screen) plus a
polygon mask clipped at the near plane; elements are painted back to front onto the cream ground.
Geometry lives in the 1080x1920 frame of the photo; textures come from the 1632x2912 source
(work3d/hi, scripts/hires.py) when present. Frames are rendered supersampled and reduced.
"""
import os, json, math
import numpy as np, cv2

def _bg():
    h = os.environ.get('SQUEEZE_BG', 'efe3d3').lstrip('#')       # RGB hex of the ground, default cream
    return [int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]   # -> BGR
BG = np.array(_bg(), np.float32)
W, H = 1080, 1920
CX, CY = 540.0, 960.0
F0 = 1037.0          # focal length of the photo in px (55 deg horizontal), a choice; the height follows from it
CAM_H = 8.0          # camera height in m, from pedestrian sizes (1.65 m) and the horizon
VP = (520.0, 890.0)  # where the street vanishes in the photo
BASE_L = (0.0, 1330.0)    # left building line meets the left frame edge
BASE_R = (1080.0, 1310.0)
FAR_V = 994.0        # far end of the street we keep (about 80 m); beyond that is painted on the back wall
# per-episode street geometry: work3d/geometry.json, passed in SQUEEZE_GEO (render.py sets it)
_GEO = os.environ.get('SQUEEZE_GEO')
if _GEO and os.path.exists(_GEO):
    _g = json.load(open(_GEO))
    VP, BASE_L, BASE_R = tuple(_g['vp']), tuple(_g['base_l']), tuple(_g['base_r'])
    FAR_V, CAM_H, F0 = _g['far_v'], _g.get('cam_h', CAM_H), _g.get('f0', F0)
NEAR = 0.05
CARD_TURN = 0.55     # share of the angle to the camera that each card turns
SS = 1.5             # supersampling
APERTURE = 0.045     # depth of field: blur diameter in px = dof * APERTURE * f * |1/z - 1/z_focus|
STRETCH = (0.25, 0.6)  # m per photo pixel along the street: the flat street fades out between these
SHADOW = 0.30        # contact shadow opacity under every figure once the street is in 3D


# ---------------------------------------------------------------- camera
class Cam:
    def __init__(self, pos, fwd, f=F0, up=(0, 1, 0), cx=CX, cy=CY):
        self.C = np.asarray(pos, np.float64)
        Fw = np.asarray(fwd, np.float64)
        self.F = Fw / np.linalg.norm(Fw)
        Rt = np.cross(np.asarray(up, np.float64), self.F)
        self.R = Rt / np.linalg.norm(Rt)
        self.U = np.cross(self.F, self.R)
        self.f, self.cx, self.cy = f, cx, cy
        self.M = np.stack([self.R, self.U, self.F])      # world -> camera rows

    @staticmethod
    def from_angles(pos, yaw, pitch, f=F0):
        return Cam(pos, (math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)), f)

    def scaled(self, s):
        c = Cam(self.C, self.F, self.f * s, cx=(self.cx + 0.5) * s - 0.5, cy=(self.cy + 0.5) * s - 0.5)
        return c

    def to_cam(self, P):
        return (np.asarray(P, np.float64) - self.C) @ self.M.T

    def project_cam(self, Pc):
        z = Pc[..., 2]
        return np.stack([self.cx + self.f * Pc[..., 0] / z, self.cy - self.f * Pc[..., 1] / z], -1)

    def project(self, P):
        return self.project_cam(self.to_cam(P))

    def ray(self, u, v):
        u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
        d = self.R * ((u - self.cx) / self.f)[..., None] + self.U * (-(v - self.cy) / self.f)[..., None] + self.F
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


def solve_c0():
    # yaw and pitch so that the street direction (+Z) lands on the vanishing point
    yaw = math.atan2(CX - VP[0], F0)         # vanishing point left of centre -> turned right
    pitch = math.atan2(CY - VP[1], F0)       # horizon above centre -> looking down
    cam = Cam.from_angles((0, CAM_H, 0), yaw, -pitch)
    p = cam.project(cam.C + np.array([0, 0, 1e6]))
    return cam, p


C0, _VPCHK = solve_c0()


def hit_plane(cam, u, v, axis, value):
    d = cam.ray(np.asarray(u, np.float64), np.asarray(v, np.float64))
    t = (value - cam.C[axis]) / d[..., axis]
    return cam.C + t[..., None] * d, t


# ---------------------------------------------------------------- folding
def rot(axis, ang):
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


class Pose:
    """Rigid transform about a hinge: world = Rm (rest - hinge) + hinge."""
    def __init__(self, Rm=None, hinge=(0, 0, 0)):
        self.Rm = np.eye(3) if Rm is None else Rm
        self.h = np.asarray(hinge, np.float64)

    def fwd(self, P):
        return (np.asarray(P) - self.h) @ self.Rm.T + self.h

    def inv(self, P):
        return (np.asarray(P) - self.h) @ self.Rm + self.h


# ---------------------------------------------------------------- scene
class Element:
    def __init__(self, name, tex, corners, kind, texcoords):
        self.name, self.tex, self.corners, self.kind = name, tex, np.asarray(corners, np.float64), kind
        self.texcoords = texcoords            # rest-pose 3D points -> texture pixel coords


def photo_map(scale, off):
    """texture coords of rest points seen by C0, in a texture that is the photo at `scale`, cropped at `off`"""
    sx, sy = scale
    def f(P):
        uv = C0.project(P)
        return np.stack([(uv[:, 0] + 0.5) * sx - 0.5 - off[0], (uv[:, 1] + 0.5) * sy - 0.5 - off[1]], -1)
    return f


def build(work, hires=True):
    img = cv2.imread(os.path.join(work, 'image.png'))
    meta = json.load(open(os.path.join(work, 'sprites.json')))
    hdir = os.path.join(work, 'hi')
    use_hi = hires and os.path.exists(os.path.join(hdir, 'hi.json'))
    if use_hi:
        hmeta = json.load(open(os.path.join(hdir, 'hi.json')))
        scale = tuple(hmeta['scale'])
        plate = cv2.imread(os.path.join(hdir, 'plate_lama.png'))
        sdir = os.path.join(hdir, 'sprites')
        boxes = {int(k): v for k, v in hmeta['boxes'].items()}
    else:
        scale = (1.0, 1.0)
        plate = cv2.imread(os.path.join(work, 'plate_lama.png'))
        sdir = os.path.join(work, 'sprites')
        boxes = {s['id']: s['box'] for s in meta['sprites']}
    Ht, Wt = plate.shape[:2]

    # planes from the photo
    XL = hit_plane(C0, BASE_L[0], BASE_L[1], 1, 0.0)[0][0]
    XR = hit_plane(C0, BASE_R[0], BASE_R[1], 1, 0.0)[0][0]
    ZF = hit_plane(C0, VP[0], FAR_V, 1, 0.0)[0][2]
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    d = C0.ray(uu, vv)
    big = 1e9
    tF = np.where(d[..., 1] < -1e-9, (0 - C0.C[1]) / np.minimum(d[..., 1], -1e-9), big)
    tL = np.where(d[..., 0] < -1e-9, (XL - C0.C[0]) / np.minimum(d[..., 0], -1e-9), big)
    tR = np.where(d[..., 0] > 1e-9, (XR - C0.C[0]) / np.maximum(d[..., 0], 1e-9), big)
    tB = np.where(d[..., 2] > 1e-9, (ZF - C0.C[2]) / np.maximum(d[..., 2], 1e-9), big)
    T = np.stack([tF, tL, tR, tB])
    which = T.argmin(0)
    P = C0.C + T.min(0)[..., None] * d

    up = lambda a: cv2.resize(a, (Wt, Ht), interpolation=cv2.INTER_LINEAR) if use_hi else a

    # figures standing beyond the back wall stay painted on it (as cards they come out giant)
    plate = plate.copy()
    far = set()
    for s in meta['sprites']:
        Pf = hit_plane(C0, s['foot'][0], s['foot'][1], 1, 0.0)[0]
        if Pf[2] > ZF * 0.97:
            far.add(s['id'])
            X0, Y0, X1, Y1 = boxes[s['id']]
            rgba = cv2.imread(os.path.join(sdir, '%02d.png' % s['id']), cv2.IMREAD_UNCHANGED)
            al = rgba[..., 3:].astype(np.float32) / 255
            roi = plate[Y0:Y1, X0:X1].astype(np.float32)
            plate[Y0:Y1, X0:X1] = (roi * (1 - al) + rgba[..., :3] * al + 0.5).astype(np.uint8)

    sky = up(sky_mask(img))
    panels = []
    names = ['floor', 'left', 'right', 'back']
    for k, nm in enumerate(names):
        m = (which == k).astype(np.uint8)
        if m.sum() == 0:
            continue
        md = cv2.dilate(m, np.ones((5, 5), np.uint8))
        a = up(cv2.GaussianBlur(md.astype(np.float32), (0, 0), 0.6))
        pts = P[m > 0]
        lo, hi = pts.min(0), pts.max(0)
        pad = 0.02 * (hi - lo) + 0.01
        lo, hi = lo - pad, hi + pad
        if nm == 'floor':
            cs = [(lo[0], 0, lo[2]), (hi[0], 0, lo[2]), (hi[0], 0, hi[2]), (lo[0], 0, hi[2])]
        elif nm == 'left':
            cs = [(XL, lo[1], lo[2]), (XL, lo[1], hi[2]), (XL, hi[1], hi[2]), (XL, hi[1], lo[2])]
        elif nm == 'right':
            cs = [(XR, lo[1], lo[2]), (XR, lo[1], hi[2]), (XR, hi[1], hi[2]), (XR, hi[1], lo[2])]
        else:
            cs = [(lo[0], lo[1], ZF), (hi[0], lo[1], ZF), (hi[0], hi[1], ZF), (lo[0], hi[1], ZF)]
        el = Element(nm, plate, cs, 'panel', photo_map(scale, (0, 0)))
        el.sky, el.alpha0, el.edge = sky, a, None
        if nm == 'floor':
            # the floor's strips along the building fronts (parked bikes, shop goods) smear when the
            # walls are gone and the street is seen at a grazing angle: let them go with the walls
            dx = np.minimum(P[..., 0] - XL, XR - P[..., 0])
            edge = (1 - np.clip(dx / 1.6, 0, 1) ** 2).astype(np.float32)
            border = 1 - np.clip(np.minimum(uu, W - 1 - uu) / 6.0, 0, 1)      # the photo's own side edges
            # where the photo saw the ground at a grazing angle one pixel covers metres of street: lying
            # flat and seen from above, that part is a long smear. It fades with the walls. Ground
            # resolution along the street is about Z^2 / (f * camera height) metres per pixel.
            mpp = (P[..., 2] ** 2 / (F0 * CAM_H)).astype(np.float32)
            thin = np.clip((mpp - STRETCH[0]) / (STRETCH[1] - STRETCH[0]), 0, 1) ** 1.5
            edge = np.maximum(edge, thin)
            el.edge = up(np.maximum(edge, border.astype(np.float32)) * (md > 0))   # md: the dilated band too
        panels.append(el)

    figs, shadows = [], []
    blob = shadow_texture()
    for s in meta['sprites']:
        if s['id'] in far:
            continue
        rgba = cv2.imread(os.path.join(sdir, '%02d.png' % s['id']), cv2.IMREAD_UNCHANGED)
        X0, Y0, X1, Y1 = s['box']
        uf, vf = s['foot']
        Pf = hit_plane(C0, uf, vf, 1, 0.0)[0]
        n = C0.C - Pf
        n[1] = 0
        n /= np.linalg.norm(n)
        ax = np.cross([0, 1, 0], n)
        ax /= np.linalg.norm(ax)
        # card plane: through Pf, spanned by ax and Y; corners = C0 rays through the sprite box corners
        cs = []
        for (u, v) in [(X0, Y1), (X1, Y1), (X1, Y0), (X0, Y0)]:
            dd = C0.ray(np.array(u, np.float64), np.array(v, np.float64))
            t = np.dot(Pf - C0.C, n) / np.dot(dd, n)
            cs.append(C0.C + t * dd)
        cs = np.array(cs)
        el = Element('fig%02d' % s['id'], rgba, cs, 'card', photo_map(scale, boxes[s['id']][:2]))
        el.foot, el.normal, el.axis, el.meta = Pf, n, ax, s
        figs.append(el)
        # soft contact shadow on the ground: an ellipse under the feet, as wide as the figure
        hw = 0.55 * np.linalg.norm(cs[1] - cs[0]) + 0.1
        hd = min(0.45, 0.6 * hw)
        sc = [Pf - ax * hw - n * hd, Pf + ax * hw - n * hd, Pf + ax * hw + n * hd, Pf - ax * hw + n * hd]
        def tmap(Pts, Pf=Pf, ax=ax, n=n, hw=hw, hd=hd, sz=blob.shape[0]):
            q = np.asarray(Pts) - Pf
            return np.stack([(q @ ax / hw * 0.5 + 0.5) * (sz - 1), (q @ n / hd * 0.5 + 0.5) * (sz - 1)], -1)
        sh = Element('shadow%02d' % s['id'], blob, sc, 'shadow', tmap)
        sh.foot = Pf
        shadows.append(sh)
    geo = dict(XL=XL, XR=XR, ZF=ZF, vp_check=_VPCHK.tolist(), hires=use_hi)
    return dict(panels=panels, figs=figs, shadows=shadows, geo=geo, img=img)


def shadow_texture(n=96):
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    r = np.sqrt(x * x + y * y)
    a = np.clip(1 - r, 0, 1) ** 1.6
    rgba = np.zeros((n, n, 4), np.uint8)
    rgba[..., :3] = (20, 22, 26)
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return rgba


def sky_mask(img):
    """The sky: one smooth region touching the top edge, above the horizon, whatever its colour
    (blue day, grey cloud, black night). Pixels close in colour to the top-centre sky sample and with
    little texture, connected to the top row."""
    Hh = img.shape[0]
    hz = int(min(max(VP[1], 0), Hh))                       # nothing below the horizon is sky
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    top = lab[:max(8, Hh // 60), img.shape[1] // 4: 3 * img.shape[1] // 4].reshape(-1, 3)
    ref = np.median(top, 0)
    spread = np.percentile(np.linalg.norm(top - ref, axis=1), 90)
    dist = np.linalg.norm(lab - ref, axis=2)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tex = cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (0, 0), 2)
    m = ((dist < max(18.0, 2.5 * spread)) & (tex < 6.0)).astype(np.uint8)
    m[hz:] = 0
    n, labm = cv2.connectedComponents(m)
    topl = set(np.unique(labm[0])) - {0}
    sk = np.isin(labm, list(topl)).astype(np.uint8)
    sk = cv2.morphologyEx(sk, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(sk.astype(np.float32), (0, 0), 1.2)


# ---------------------------------------------------------------- poses of the pop-up panels
def panel_pose(name, fold, geo):
    """fold 0 = upright (the photo), 1 = flat on the ground, opened outward."""
    ang = fold * math.pi / 2
    if name == 'left':
        return Pose(rot((0, 0, 1), ang), (geo['XL'], 0, 0))       # top swings to -X
    if name == 'right':
        return Pose(rot((0, 0, 1), -ang), (geo['XR'], 0, 0))
    if name == 'back':
        return Pose(rot((1, 0, 0), ang), (0, 0, geo['ZF']))       # top swings to +Z
    return Pose()


def fade(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


# ---------------------------------------------------------------- renderer
def clip_near(Pc):
    out = []
    n = len(Pc)
    for i in range(n):
        a, b = Pc[i], Pc[(i + 1) % n]
        ia, ib = a[2] > NEAR, b[2] > NEAR
        if ia:
            out.append(a)
        if ia != ib:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


def blur_rgba(rgb_pre, a, sigma):
    k = (0, 0)
    return cv2.GaussianBlur(rgb_pre, k, sigma), cv2.GaussianBlur(a, k, sigma)


def draw(out, cam, el, pose, tex_alpha=None, opacity=1.0, coc=None, floor_dof=None):
    """coc: blur diameter in canvas px for the whole element; floor_dof: (k, z_focus) for a
    per-pixel blur on a ground-plane element (its depth varies across the screen)."""
    Hc, Wc = out.shape[:2]
    world = pose.fwd(el.corners)
    Pc = cam.to_cam(world)
    poly = clip_near(Pc)
    if len(poly) < 3:
        return
    scr = cam.project_cam(poly)
    pad = 2 + (int(math.ceil(coc)) if coc else 0) + (6 if floor_dof else 0)
    x0, y0 = np.floor(scr.min(0)).astype(int) - pad
    x1, y1 = np.ceil(scr.max(0)).astype(int) + pad + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, Wc), min(y1, Hc)
    if x1 <= x0 or y1 <= y0:
        return
    # 4 well-spread points of the clipped polygon (centroid + vertices for a triangle)
    if len(poly) >= 4:
        idx = np.linspace(0, len(poly), 5)[:4].astype(int)
        q = poly[idx]
    else:
        q = np.vstack([poly, poly.mean(0, keepdims=True)])
    qw = q @ cam.M + cam.C                       # camera -> world
    qr = pose.inv(qw)                            # world -> rest pose
    tex_pts = el.texcoords(qr)
    scr_pts = cam.project_cam(q) - np.array([x0, y0])
    Hm = cv2.getPerspectiveTransform(scr_pts.astype(np.float32), tex_pts.astype(np.float32))
    tex = el.tex if tex_alpha is None else np.dstack([el.tex[..., :3], tex_alpha])
    if tex.shape[2] == 3:
        tex = np.dstack([tex, np.full(tex.shape[:2], 255, np.uint8)])
    warped = cv2.warpPerspective(tex, Hm, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.round((scr - np.array([x0, y0])) * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
    a = (warped[..., 3].astype(np.float32) / 255) * (mask.astype(np.float32) / 255) * opacity
    rgb = warped[..., :3].astype(np.float32) * a[..., None]          # premultiplied
    if coc and coc > 0.6:
        rgb, a = blur_rgba(rgb, a, coc / 2.0)
    elif floor_dof is not None:
        k, zf = floor_dof
        # depth of every pixel on the ground plane (Y = 0) of this element
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        d = cam.ray(xs, ys)
        t = -cam.C[1] / np.where(np.abs(d[..., 1]) > 1e-9, d[..., 1], -1e-9)
        z = np.where(t > 0, t * (d @ cam.F), 1e6)
        c = np.clip(k * np.abs(1 / np.maximum(z, 0.1) - 1 / zf), 0, 14).astype(np.float32)
        if c.max() > 0.6:
            levels = [0.0, 2.0, 4.5, 8.0, 14.0]
            stack = [(rgb, a)] + [blur_rgba(rgb, a, lv / 2.0) for lv in levels[1:]]
            out_rgb = np.zeros_like(rgb)
            out_a = np.zeros_like(a)
            for i in range(len(levels)):
                lo = levels[i - 1] if i else -1.0
                hi = levels[i + 1] if i + 1 < len(levels) else 1e9
                cen = levels[i]
                wgt = np.where(c <= cen, np.clip((c - lo) / max(cen - lo, 1e-6), 0, 1),
                               np.clip((hi - c) / max(hi - cen, 1e-6), 0, 1)).astype(np.float32)
                if i == 0:
                    wgt = np.clip((levels[1] - c) / levels[1], 0, 1).astype(np.float32)
                out_rgb += stack[i][0] * wgt[..., None]
                out_a += stack[i][1] * wgt
            rgb, a = out_rgb, out_a
    roi = out[y0:y1, x0:x1]
    roi[:] = roi * (1 - a[..., None]) + rgb


def render(scene, cam, fold, sky_keep, dof=0.0, focus=None, ss=SS):
    """fold: 0 photo .. 1 street flat; sky_keep: 1 sky visible; dof: 0..1 depth-of-field amount;
    focus: point in focus (default: what the camera looks at, 15 m ahead)."""
    cs = cam.scaled(ss)
    Hc, Wc = int(round(H * ss)), int(round(W * ss))
    out = np.empty((Hc, Wc, 3), np.float32)
    out[:] = BG
    geo = scene['geo']
    if focus is None:
        focus = cam.C + cam.F * 15.0
    zf = max(float(np.dot(np.asarray(focus) - cam.C, cam.F)), 0.5)
    kdof = dof * APERTURE * cs.f
    order = {'back': 0, 'floor': 1, 'left': 2, 'right': 3}
    gone = fade((fold - 0.985) / 0.015)   # only once flat (edge-on from the low camera), and quickly
    for el in sorted(scene['panels'], key=lambda e: order[e.name]):
        alpha = el.alpha0 * (1 - (1 - sky_keep) * el.sky)
        # facades and the far wall dissolve as they land flat: lying down they are long smears,
        # and edge-on (the line) they are invisible anyway; only the street sheet stays
        op = 1.0 if el.name == 'floor' else 1.0 - gone
        if op <= 0.002:
            continue
        if el.edge is not None and gone > 0:
            alpha = alpha * (1 - gone * el.edge)
        fd = (kdof, zf) if (el.name == 'floor' and kdof > 0) else None
        draw(out, cs, el, panel_pose(el.name, fold, geo), (alpha * 255).clip(0, 255).astype(np.uint8), op,
             floor_dof=fd)
    if fold > 0.01:
        for el in scene['shadows']:
            z = float(np.dot(el.foot - cam.C, cam.F))
            draw(out, cs, el, Pose(), opacity=SHADOW * fade(fold / 0.6),
                 coc=kdof * abs(1 / max(z, 0.1) - 1 / zf) if kdof else None)
    figs = sorted(scene['figs'], key=lambda e: -np.linalg.norm(e.foot - cam.C))
    for el in figs:
        # cards turn part of the way toward the camera (none at all from the photo's own camera),
        # so from the side they stay readable paper cut-outs instead of slivers
        v = cam.C - el.foot
        v[1] = 0
        n = el.normal
        ang = math.atan2(n[2] * v[0] - n[0] * v[2], n[0] * v[0] + n[2] * v[2])
        z = float(np.dot(el.foot + np.array([0, 0.8, 0]) - cam.C, cam.F))
        draw(out, cs, el, Pose(rot((0, 1, 0), CARD_TURN * ang), el.foot),
             coc=kdof * abs(1 / max(z, 0.1) - 1 / zf) if kdof else None)
    im = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    if ss != 1:
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    return im


if __name__ == '__main__':
    import sys
    work = sys.argv[1] if len(sys.argv) > 1 else 'work3d'
    sc = build(work)
    print('geo', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in sc['geo'].items()})
    im = render(sc, C0, 0.0, 1.0)
    ref = sc['img']
    d = np.abs(im.astype(np.int16) - ref.astype(np.int16)).max(2)
    hole = cv2.imread(os.path.join(work, 'hole.png'), cv2.IMREAD_GRAYSCALE)
    print('C0 render vs photo: mean %.3f, px>24 outside holes: %d' % (d.mean(), ((d > 24) & (hole == 0)).sum()))
    cv2.imwrite(os.path.join(work, 'c0_check.png'), im)
