"""Squeeze kit: one command line for the whole template.

    python kit.py doctor                       is everything installed?
    python kit.py new PHOTO [--name N] [--x 0.5] [--y 0.5]   crop to 9:16, start build/N
    python kit.py cut N                        find people and vehicles, clean plate, seam order (minutes)
    python kit.py geometry N [flags]           guess or set the street in 3D, writes geo_check.jpg
    python kit.py stills N                     seven key frames in one picture (preview.jpg), about a minute
    python kit.py render N [--fps 60]          the 13 s loop, out/N_60fps.mp4
    python kit.py score N TRACK [--start S]    music under it, -14 LUFS, out/N_60fps_music.mp4
    python kit.py all PHOTO --name N [--track TRACK]   everything above in a row

Settings per project live in build/N/brief.json: ground colour ("bg", RGB hex, default efe3d3 cream),
fps, track and start. SQUEEZE_BUILD / SQUEEZE_OUT move the build and out folders (big files).
"""
import os, sys, json, shutil, subprocess, argparse, time

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(ROOT, 'scripts')
BUILD = os.environ.get('SQUEEZE_BUILD', os.path.join(ROOT, 'build'))
OUT = os.environ.get('SQUEEZE_OUT', os.path.join(ROOT, 'out'))
PY = sys.executable
# when the street falls into 3D (render.py: Z0); the music hit lands here
HIT = 2.53
# key frames for the preview (60 fps): strip, opening, full photo, folding, the line, the reveal, depth, climbing back
STILLS = [0, 70, 150, 230, 278, 380, 480, 570]


def bdir(name):
    return os.path.join(BUILD, name)


def brief(name, **upd):
    p = os.path.join(bdir(name), 'brief.json')
    b = json.load(open(p)) if os.path.exists(p) else dict(name=name, bg='efe3d3', fps=60)
    if upd:
        b.update({k: v for k, v in upd.items() if v is not None})
        json.dump(b, open(p, 'w'), indent=1)
    return b


def env(name):
    b = brief(name)
    e = dict(os.environ)
    e.update(SQUEEZE_BG=b.get('bg', 'efe3d3'), SQUEEZE_FPS=str(b.get('fps', 60)),
             SQUEEZE_GEO=os.path.join(bdir(name), 'geometry.json'),
             MIN_H='26', ALLOW_SIDE='1', PYTHONIOENCODING='utf-8')
    w = os.path.join(ROOT, 'models', 'yolo11x-seg.pt')
    if os.path.exists(w):
        e['SQUEEZE_YOLO'] = w
    return e


def run(name, script, *args, cwd=None):
    t = time.time()
    cmd = [PY, os.path.join(SCRIPTS, script)] + [str(a) for a in args]
    print('>', script, ' '.join(str(a) for a in args), flush=True)
    r = subprocess.run(cmd, env=env(name) if name else None, cwd=cwd)
    if r.returncode:
        raise SystemExit('%s failed (exit %d)' % (script, r.returncode))
    print('  %.0f s' % (time.time() - t), flush=True)


# ------------------------------------------------------------------ commands
def doctor(a):
    ok = True
    print('python', sys.version.split()[0], sys.executable)
    for mod in ('numpy', 'cv2', 'PIL', 'numba', 'ultralytics', 'torch', 'simple_lama_inpainting'):
        try:
            m = __import__(mod)
            print('  ok      ', mod, getattr(m, '__version__', ''))
        except Exception as e:
            ok = False
            print('  MISSING ', mod, '(pip install -r requirements.txt)')
    for tool in ('ffmpeg', 'ffprobe'):
        p = shutil.which(tool)
        print('  ok      ' if p else '  MISSING ', tool, p or '')
        ok &= bool(p)
    w = os.environ.get('SQUEEZE_YOLO') or os.path.join(ROOT, 'models', 'yolo11x-seg.pt')
    print('  ok      ' if os.path.exists(w) else '  later   ', 'YOLO11x-seg weights',
          w if os.path.exists(w) else '(about 120 MB, downloaded by ultralytics on the first cut)')
    lama = os.path.join(os.path.expanduser('~'), '.cache', 'torch', 'hub', 'checkpoints', 'big-lama.pt')
    print('  ok      ' if os.path.exists(lama) else '  later   ', 'LaMa weights',
          lama if os.path.exists(lama) else '(about 200 MB, downloaded by simple-lama-inpainting on the first cut)')
    os.makedirs(BUILD, exist_ok=True)
    free = shutil.disk_usage(BUILD).free / 2 ** 30
    print('  ok      ' if free > 3 else '  LOW     ', 'free space for build/: %.1f GB (one photo needs about 1 GB)' % free)
    print('READY' if ok else 'NOT READY')


def new(a):
    name = a.name or os.path.splitext(os.path.basename(a.photo))[0].lower().replace(' ', '-')
    os.makedirs(bdir(name), exist_ok=True)
    run(None, 'prep.py', a.photo, bdir(name), '--x', a.x, '--y', a.y)
    brief(name, photo=os.path.abspath(a.photo), crop=[a.x, a.y])
    print('project', name, '->', bdir(name), '(check crop_check.jpg)')
    return name


def cut(a):
    d = bdir(a.name)
    src = os.path.join(d, 'src.png')
    models = os.path.join(ROOT, 'models')
    os.makedirs(models, exist_ok=True)
    run(a.name, 'segment.py', src, d, cwd=models)        # people and vehicles as cut-outs (weights land in models/)
    run(a.name, 'inpaint.py', d)                         # LaMa plate behind them
    run(a.name, 'hires.py', src, d)                      # full-resolution textures for the 3D close-ups
    run(a.name, 'carve.py', d, 'x')                      # seam order for the sideways squeeze
    meta = json.load(open(os.path.join(d, 'sprites.json')))
    print('found %d people and vehicles; check seg_debug.png' % len(meta['sprites']))


def geometry(a):
    args = [bdir(a.name)]
    for k in ('vp', 'base_l', 'base_r', 'far_v', 'cam_h'):
        v = getattr(a, k)
        if v is not None:
            args += ['--' + k.replace('_', '-'), v]
    run(a.name, 'geometry.py', *args)


def stills(a):
    d = bdir(a.name)
    out = os.path.join(d, 'stills')
    shutil.rmtree(out, ignore_errors=True)
    fps = brief(a.name).get('fps', 60)
    frames = [int(round(f * fps / 60)) for f in STILLS]
    run(a.name, 'render.py', d, out, '--work3d', d, '--frames', ','.join(map(str, frames)))
    import cv2, numpy as np
    ims = [cv2.imread(os.path.join(out, 's_%04d.png' % f)) for f in frames]
    ims = [cv2.resize(i, (270, 480), interpolation=cv2.INTER_AREA) for i in ims]
    gap = np.full((480, 6, 3), 40, np.uint8)
    row = []
    for i in ims:
        row += [i, gap]
    sheet = np.hstack(row[:-1])
    cv2.imwrite(os.path.join(d, 'preview.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print('preview ->', os.path.join(d, 'preview.jpg'))


def render(a):
    d = bdir(a.name)
    b = brief(a.name, fps=a.fps)
    os.makedirs(OUT, exist_ok=True)
    mp4 = os.path.join(OUT, '%s_%dfps.mp4' % (a.name, b['fps']))
    run(a.name, 'render.py', d, mp4, '--work3d', d, '--crf', a.crf)
    run(a.name, 'render.py', d, 'x', '--work3d', d, '--track', os.path.join(d, 'track.json'))
    run(a.name, 'cues.py', os.path.join(d, 'track.json'), os.path.join(OUT, '%s_cues.csv' % a.name))
    print('video ->', mp4)


def score(a):
    b = brief(a.name, track=os.path.abspath(a.track) if a.track else None, start=a.start)
    if not b.get('track'):
        raise SystemExit('no track: kit.py score NAME TRACK')
    mp4 = os.path.join(OUT, '%s_%dfps.mp4' % (a.name, b.get('fps', 60)))
    out = os.path.splitext(mp4)[0] + '_music.mp4'
    args = [mp4, b['track'], out, '--hit', HIT]
    args += ['--start', b['start']] if b.get('start') is not None else ['--auto']
    run(None, 'score.py', *args)
    print('scored ->', out)


def all_(a):
    a.name = new(a)
    cut(a)
    geometry(argparse.Namespace(name=a.name, vp=None, base_l=None, base_r=None, far_v=None, cam_h=None))
    stills(a)
    render(a)
    if a.track:
        score(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('doctor')
    for nm in ('new', 'all'):
        p = sp.add_parser(nm)
        p.add_argument('photo')
        p.add_argument('--name')
        p.add_argument('--x', type=float, default=0.5)
        p.add_argument('--y', type=float, default=0.5)
        if nm == 'all':
            p.add_argument('--track')
            p.add_argument('--start', type=float)
            p.add_argument('--fps', type=int, default=60)
            p.add_argument('--crf', type=int, default=16)
    for nm in ('cut', 'stills'):
        sp.add_parser(nm).add_argument('name')
    p = sp.add_parser('geometry')
    p.add_argument('name')
    p.add_argument('--vp', help='X,Y')
    p.add_argument('--base-l', dest='base_l', type=float)
    p.add_argument('--base-r', dest='base_r', type=float)
    p.add_argument('--far-v', dest='far_v', type=float)
    p.add_argument('--cam-h', dest='cam_h', type=float)
    p = sp.add_parser('render')
    p.add_argument('name')
    p.add_argument('--fps', type=int)
    p.add_argument('--crf', type=int, default=16)
    p = sp.add_parser('score')
    p.add_argument('name')
    p.add_argument('track', nargs='?')
    p.add_argument('--start', type=float)
    p = sp.add_parser('set')
    p.add_argument('name')
    p.add_argument('key', choices=['bg', 'fps'])
    p.add_argument('value')
    a = ap.parse_args()
    if a.cmd == 'set':
        brief(a.name, **{a.key: int(a.value) if a.key == 'fps' else a.value.lstrip('#')})
        print(brief(a.name))
        return
    {'doctor': doctor, 'new': new, 'cut': cut, 'geometry': geometry, 'stills': stills, 'render': render,
     'score': score, 'all': all_}[a.cmd](a)


if __name__ == '__main__':
    main()
