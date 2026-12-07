"""Render the squeeze loop.

    python scripts/render.py work renders/main [--work3d work3d] [--frames a-b] [--scale 0.5] [--track out.json]

One cycle = 13 s at 30 fps (390 frames); frame 0 is the narrow strip.
  horizontal squeeze (2D): the image narrows by its seam order (rank_x) -> a column of signs
  street phase (3D):       the photo becomes a street in space (street3d.py); the camera comes down,
                           the facades fold flat like a pop-up book, the street is a line for a beat,
                           then the camera swings round at eye level and the line opens into depth,
                           and everything stands back up into the photo (phase3d.py)
"""
import os, sys, json, math, argparse
import numpy as np, cv2

FPS = int(os.environ.get('SQUEEZE_FPS', 60))
CYCLE = 13.0
Z0, ZLEN = 2.53, 8.0          # the 3D street phase (scripts/phase3d.py) sits between the full-frame breaths
XFADE = 0.25                  # s: photo <-> render crossfade at both ends of it
MOTION_BLUR = False           # tried in the polish pass; off, it read as smear
SHUTTER = 0.5                 # motion blur: fraction of a frame the shutter is open (180 deg)
BLUR_PX = 4.0                 # subframes are spaced at most about this many px apart (up to 5)
_h = os.environ.get('SQUEEZE_BG', 'efe3d3').lstrip('#')
BG = (int(_h[4:6], 16), int(_h[2:4], 16), int(_h[0:2], 16))   # BGR of the ground (default cream, RGB 239 227 211)
MIN_W, MIN_H = 140, 4

# (start, end, axis, kind, power): open = a goes 0 -> 1, close = 1 -> 0
SEGMENTS = [
    (0.00, 0.20, 'x', 'hold0', 0),
    (0.20, 2.23, 'x', 'open', 2.0),
    (2.23, 2.53, 'x', 'hold1', 0),
    (Z0, Z0 + ZLEN, 'z', 'street', 0),          # walls fold down, the street becomes a line, opens into depth
    (Z0 + ZLEN, Z0 + ZLEN + 0.3, 'x', 'hold1', 0),
    (Z0 + ZLEN + 0.3, Z0 + ZLEN + 2.3, 'x', 'close', 2.0),
    (Z0 + ZLEN + 2.3, CYCLE, 'x', 'hold0', 0),
]
# the flat vertical squeeze of the first cut (rank_y + line-up) is still in Squeeze.frame(axis='y')


def sease(u, p):
    u = min(max(u, 0.0), 1.0)
    return 0.5 * (2 * u) ** p if u < 0.5 else 1 - 0.5 * (2 - 2 * u) ** p


def state(t):
    t = t % CYCLE
    for a, b, axis, kind, p in SEGMENTS:
        if a <= t < b or (b == CYCLE and t >= a):
            u = (t - a) / (b - a)
            if kind == 'street':
                return axis, t - a, kind
            if kind == 'hold0':
                return axis, 0.0, kind
            if kind == 'hold1':
                return axis, 1.0, kind
            e = sease(u, 3.0)                    # expressive S-curve for every transition
            if kind == 'open':
                return axis, e, kind
            return axis, 1 - e, kind
    return 'x', 0.0, 'hold0'


class Squeeze:
    def __init__(self, work):
        self.img = cv2.imread(os.path.join(work, 'image.png'))
        self.plate = cv2.imread(os.path.join(work, 'plate.png'))
        self.rx = np.load(os.path.join(work, 'rank_x.npy'))
        py = os.path.join(work, 'rank_y.npy')          # only the flat line-up of the first cut needs it
        self.ry = np.load(py) if os.path.exists(py) else None
        meta = json.load(open(os.path.join(work, 'sprites.json')))
        self.H, self.W = self.img.shape[:2]
        self.sprites = []
        for s in sorted(meta['sprites'], key=lambda s: s['foot'][1]):      # far first, near on top
            rgba = cv2.imread(os.path.join(work, 'sprites', '%02d.png' % s['id']), cv2.IMREAD_UNCHANGED)
            self.sprites.append((s, rgba[..., :3].astype(np.float32), rgba[..., 3:].astype(np.float32) / 255))

    def frame(self, axis, a):
        H, W = self.H, self.W
        out = np.empty((H, W, 3), np.uint8)
        out[:] = BG
        info = dict(axis=axis, a=round(float(a), 4))
        if axis == 'x':
            n = int(round((W - MIN_W) * (1 - a)))
            keep = self.rx >= n
            w = W - n
            x0 = n // 2
            out[:, x0:x0 + w] = self.img[keep].reshape(H, w, 3)
            info.update(width=w)
            return out, info
        n = int(round((H - MIN_H) * (1 - a)))
        if n == 0:                      # full frame: the untouched image, so the axis hand-off cannot pop
            info.update(height=H)
            return self.img.copy(), info
        keep = self.ry >= n
        h = H - n
        y0 = n // 2
        out[y0:y0 + h] = self.plate.transpose(1, 0, 2)[keep.T].reshape(W, h, 3).transpose(1, 0, 2)
        cnt = np.cumsum(keep, axis=0, dtype=np.int32)
        f = out.astype(np.float32)
        for s, rgb, al in self.sprites:
            xf, yf = s['foot']
            X0, Y0, X1, Y1 = s['box']
            ny = y0 + max(0, int(cnt[yf, xf]) - 1) if n else yf
            top = ny - (yf - Y0)
            sy0, sy1 = max(0, top), min(H, top + (Y1 - Y0))
            if sy1 <= sy0:
                continue
            r0 = sy0 - top
            r1 = r0 + (sy1 - sy0)
            dst = f[sy0:sy1, X0:X1]
            dst[:] = dst * (1 - al[r0:r1]) + rgb[r0:r1] * al[r0:r1]
        info.update(height=h)
        return np.clip(f + 0.5, 0, 255).astype(np.uint8), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('out')
    ap.add_argument('--frames', default=None)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--track', default=None)
    ap.add_argument('--cycles', type=int, default=1)
    ap.add_argument('--work3d', default='work3d')
    ap.add_argument('--crf', type=int, default=16)
    args = ap.parse_args()
    total = int(round(CYCLE * FPS)) * args.cycles
    if args.frames and ',' in args.frames:       # a list of single frames: 0,75,224
        frames = [int(v) for v in args.frames.split(',')]
    elif args.frames:
        a, b = args.frames.split('-')
        frames = range(int(a), int(b) + 1)
    else:
        frames = range(total)
    if args.track:
        rows = []
        for fr in range(total):
            axis, a, kind = state(fr / FPS)
            rows.append(dict(f=fr, axis=axis, a=round(a, 4), kind=kind))
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import phase3d
        json.dump(dict(fps=FPS, cycle=CYCLE, total=total, segments=SEGMENTS, z0=Z0,
                       zsegments=phase3d.SEG, frames=rows), open(args.track, 'w'), indent=0)
        print('track', args.track)
        return
    sq = Squeeze(args.work)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.environ['SQUEEZE_GEO'] = os.path.join(args.work3d, 'geometry.json')
    import street3d, phase3d
    scene = street3d.build(args.work3d)
    pts = np.array([e.foot + np.array([0, 0.9, 0]) for e in scene['figs']])
    pipe = None
    if args.out.endswith('.mp4'):          # stream straight into ffmpeg: no frames on disk
        import subprocess
        h0, w0 = int(round(1920 * args.scale)), int(round(1080 * args.scale))
        pipe = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                                 '-s', '%dx%d' % (w0, h0), '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                                 '-crf', str(args.crf), '-preset', 'slow', '-pix_fmt', 'yuv420p',
                                 '-movflags', '+faststart', args.out], stdin=subprocess.PIPE)
        diffs, prev = [], None
    else:
        os.makedirs(args.out, exist_ok=True)
    for fr in frames:
        axis, a, kind = state(fr / FPS)
        if axis == 'z':
            cam, fold, sky, lab, dof, focus = phase3d.state_full(a)
            if lab == 'photo':
                im = sq.img.copy()
            else:
                travel = phase3d.screen_motion(a, SHUTTER / FPS, pts)
                nsub = 1 if not MOTION_BLUR else int(min(5, max(1, math.ceil(travel / BLUR_PX - 0.25))))
                if nsub == 1:
                    im = street3d.render(scene, cam, fold, sky, dof, focus)
                else:
                    acc = np.zeros((1920, 1080, 3), np.float32)
                    for k in range(nsub):
                        ts = a + SHUTTER / FPS * ((k + 0.5) / nsub - 0.5)
                        c2, f2, s2, l2, d2, fo2 = phase3d.state_full(ts)
                        acc += street3d.render(scene, c2, f2, s2, d2, fo2)
                    im = (acc / nsub + 0.5).astype(np.uint8)
                # ease from the untouched photo into the render (and back) while the camera barely moves,
                # so the switch to the hi-res textures cannot be seen
                w = min(1.0, a / XFADE, (ZLEN - a) / XFADE)
                if w < 1:
                    w = w * w * (3 - 2 * w)
                    im = (sq.img.astype(np.float32) * (1 - w) + im.astype(np.float32) * w + 0.5).astype(np.uint8)
            info = dict(axis='z', t=round(a, 3), label=lab, fold=round(fold, 3), dof=round(dof, 2))
        else:
            im, info = sq.frame(axis, a)
        if args.scale != 1.0:
            im = cv2.resize(im, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        if pipe:
            pipe.stdin.write(np.ascontiguousarray(im).tobytes())
            small = cv2.resize(im, (135, 240), interpolation=cv2.INTER_AREA).astype(np.int16)
            if prev is not None:
                diffs.append((float(np.abs(small - prev).mean()), fr))
            prev = small
        else:
            cv2.imwrite(os.path.join(args.out, 's_%04d.png' % fr), im)
        if fr % 24 == 0:
            print(fr, info, flush=True)
    if pipe:
        pipe.stdin.close()
        pipe.wait()
        diffs.sort(reverse=True)
        print('largest frame-to-frame changes (mean abs, frame):', [(round(d, 1), f) for d, f in diffs[:8]])


if __name__ == '__main__':
    main()
