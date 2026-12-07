"""Cue sheet for laying sound by hand.

    python scripts/cues.py [renders/track.json] [deliver/cues.csv]
"""
import os, sys, json, csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'renders', 'track.json')
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'deliver', 'cues.csv')
T = json.load(open(src))
FPS = T['fps']
WHAT = {
    ('x', 'hold0'): 'strip of signs holds (13 % width)',
    ('x', 'open'): 'opens sideways, slow then fast (ease-in)',
    ('x', 'hold1'): 'full street, breath',
    ('y', 'close'): 'squeezes from top and bottom, fast then slow (ease-out)',
    ('y', 'hold0'): 'line-up: everyone standing on one line',
    ('y', 'open'): 'line opens up and down, slow then fast (ease-in)',
    ('y', 'hold1'): 'full street, breath',
    ('x', 'close'): 'squeezes from the sides, fast then slow (ease-out)',
    ('z', 'street'): '3D street phase',
}
ZWHAT = {
    ('photo', 'line'): 'camera drops from the footbridge to the ground; the facades fold outward like a pop-up book, the sky dissolves',
    ('line', 'line'): 'the street is a single line, everyone standing on it',
    ('line', 'drift'): 'camera rises and swings left at eye level: the line opens into depth, the crowd spreads out',
    ('drift', 'photo'): 'camera climbs back to the footbridge; the facades stand back up, the sky returns',
}
rows = []
for a, b, axis, kind, p in T['segments']:
    if kind == 'street':
        for za, zb, k0, kv, k1, *_ in T['zsegments']:
            rows.append((a + za, ZWHAT[(k0, k1)], zb - za))
        continue
    rows.append((a, 'start: ' + WHAT[(axis, kind)], b - a))
    if kind == 'close':
        rows.append((b, 'lands: ' + ('the line-up' if axis == 'y' else 'the strip of signs'), 0))
rows.append((T['cycle'], 'end = loop point (frame 0 is the strip again)', 0))
os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['seconds', 'frame', 'duration_s', 'event'])
    for t, e, d in rows:
        w.writerow(['%.3f' % t, int(round(t * FPS)), '%.2f' % d if d else '', e])
print(open(dst).read())
