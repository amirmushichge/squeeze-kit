"""Put a music track under the video: pick the excerpt, cut it to the picture, mix to -14 LUFS.

    python scripts/score.py video.mp4 track.wav out.mp4 [--start S | --auto] [--hit 2.53] [--lufs -14] [--tp -1.5]

--start S   the track second that plays at video 0.0
--auto      find the biggest lift in energy in the track (a drop, a chorus coming in) and land it on
            --hit, the video second where the street falls into 3D (2.53 s in this template)
The video stream is copied untouched; the source files are never changed. After the mix it measures
the result (integrated loudness, true peak, clipped samples) and prints the audit.
"""
import os, sys, json, argparse, subprocess, re
import numpy as np

SR = 48000


def probe_dur(f):
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f],
                                capture_output=True, text=True).stdout.strip())


def decode(f, sr=22050, mono=True):
    ch = ['-ac', '1'] if mono else []                  # mono only for analysis: the downmix changes peaks
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', f, '-map', '0:a:0'] + ch + ['-ar', str(sr), '-f', 'f32le', '-'],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.float32), sr


def auto_start(track, hit, length):
    x, sr = decode(track)
    hop = sr // 20                                       # 50 ms
    n = len(x) // hop
    rms = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms)
    w = 30                                               # 1.5 s each side
    best, bi = -1e9, None
    for i in range(w, n - w):
        s = i * 0.05 - hit
        if s < 0 or s + length > len(x) / sr - 0.2:
            continue
        lift = db[i:i + w].mean() - db[i - w:i].mean()
        if lift > best:
            best, bi = lift, i
    if bi is None:
        return 0.0, 0.0
    # snap to the strongest attack within 0.2 s
    seg = db[max(bi - 4, 1):bi + 5]
    flux = np.diff(db[max(bi - 5, 0):bi + 5])
    k = int(np.argmax(flux)) if len(flux) else 0
    t = (max(bi - 5, 0) + k + 1) * 0.05
    return t - hit, best


def measure(f):
    p = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', f, '-map', '0:a', '-af',
                        'ebur128=peak=true',
                        '-f', 'null', '-'], capture_output=True, text=True).stderr
    I = float(re.findall(r'I:\s+(-?[\d.]+) LUFS', p)[-1])
    tp = float(re.findall(r'Peak:\s+(-?[\d.]+|-inf) dBFS', p)[-1])
    x, _ = decode(f, SR, mono=False)                               # decoded samples at or over full scale = clipped
    return dict(lufs=I, true_peak_dbtp=tp, sample_peak_dbfs=round(float(20 * np.log10(np.abs(x).max() + 1e-12)), 2),
                clipped=int((np.abs(x) >= 0.999).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('track')
    ap.add_argument('out')
    ap.add_argument('--start', type=float)
    ap.add_argument('--auto', action='store_true')
    ap.add_argument('--hit', type=float, default=2.53)
    ap.add_argument('--lufs', type=float, default=-14.0)
    ap.add_argument('--tp', type=float, default=-1.5)
    ap.add_argument('--fade-in', type=float, default=0.08)
    ap.add_argument('--fade-out', type=float, default=0.6)
    a = ap.parse_args()
    if os.path.abspath(a.out) in (os.path.abspath(a.video), os.path.abspath(a.track)):
        raise SystemExit('out must be a new file')
    dur = probe_dur(a.video)
    start = a.start
    if start is None:
        start, lift = auto_start(a.track, a.hit, dur)
        print('auto: track %.2f s lands on video %.2f s (energy lift %.1f dB)' % (start + a.hit, a.hit, lift))
    chain = ('atrim=start=%.4f:duration=%.4f,asetpts=PTS-STARTPTS,aresample=%d,'
             'afade=t=in:st=0:d=%.3f,afade=t=out:st=%.4f:d=%.3f' % (start, dur, SR, a.fade_in, dur - a.fade_out, a.fade_out))
    # loudness: measure, then a linear gain to the target (no compression); a true-peak limiter only if needed
    p = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', a.track, '-af',
                        chain + ',loudnorm=I=%g:TP=%g:LRA=11:print_format=json' % (a.lufs, a.tp), '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    m = json.loads(p[p.rindex('{'):p.rindex('}') + 1])
    gain = a.lufs - float(m['input_i'])
    peak_after = float(m['input_tp']) + gain
    lim = ''
    if peak_after > a.tp:
        lim = ',alimiter=limit=%.4f:attack=1:release=60:level=false' % (10 ** ((a.tp - 0.3) / 20))
    af = chain + ',volume=%.3fdB%s' % (gain, lim)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', a.video, '-i', a.track, '-filter_complex', '[1:a]' + af + '[a]',
                    '-map', '0:v', '-map', '[a]', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '320k', '-ar', str(SR),
                    '-shortest', '-movflags', '+faststart', a.out], check=True)
    res = measure(a.out)
    res.update(start=round(start, 3), gain_db=round(gain, 2), limiter=bool(lim), video_s=round(dur, 3))
    ok = abs(res['lufs'] - a.lufs) <= 1.0 and res['true_peak_dbtp'] <= a.tp + 0.5 and not res['clipped']
    print(json.dumps(res), 'PASS' if ok else 'CHECK')
    json.dump(res, open(os.path.splitext(a.out)[0] + '_audio.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
