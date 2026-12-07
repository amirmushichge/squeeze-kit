# Squeeze kit: playbook for the agent

You are the user's producer for this template. The user gave you this folder (Claude Code, Codex, Cursor or similar)
and wants the Squeeze video made from **their own street photo**. Set it up, ask three questions, check the
in-between pictures with your own eyes, render, put their music under it. The user never needs to read code or this
file.

## What the template makes

A 13-second vertical loop (1080x1920, 60 fps) on a flat ground colour. Everything is code, no video model:

| Seconds | What happens |
|---|---|
| 0.0-2.2 | The photo starts as a thin column of shop signs and opens sideways into the full street. Content-aware squeeze (seam carving): the signs keep their shape, the space between them goes first. |
| 2.5-4.5 | The camera drops to the ground. The building fronts fold outward like a pop-up book and the sky dissolves. For a beat the whole street is one line with everyone standing on it. |
| 4.7-8.0 | The camera swings round at eye level and the line opens into a paper diorama: people and vehicles stand as cut-outs in depth, with soft shadows and depth of field. |
| 8.0-10.5 | The camera climbs back, the walls stand up, the sky returns: the untouched photo. |
| 10.8-13.0 | It squeezes from the sides back to the column of signs and loops. |

How: YOLO11x-seg finds people and vehicles and cuts them out; LaMa paints the street behind them; seam carving
gives the sideways squeeze; the photo is read as a 3D street (floor, two walls, a far wall) from one camera and
rendered plane by plane in Python.

**Locked:** the motion, camera path, timing and eases. They were tuned together.
**Free:** the photo and its crop, the ground colour, frame rate (60 or 30), the music and where it starts.

## How to talk to the user

- Their language. Short. One question per message, numbered ("Question 2 of 3").
- Always give a default so "ok" moves on. Never paste code or logs; say what you are doing in one line.
- Before anything slow (the cut, the render) say how long it will take on their machine.
- Never install anything without asking first, naming what it is and where it goes.

## Step 0: welcome (one message)

Say in 3 lines what they get (their street photo squeezed into a column of signs, folded into a paper diorama
and back, 13 s, vertical) and that it takes three questions, a few minutes of processing and a render. Ask
for the photo (question 1).

## Step 1: setup (do it yourself, report in one line)

1. Python 3.10+ (`python --version` / `python3` / `py`). If missing, tell them how to get it and wait.
2. `python -m venv .venv`, then `.venv/Scripts/python -m pip install -r requirements.txt` (Windows) or
   `.venv/bin/python -m pip install -r requirements.txt`. **Ask before installing**: it is about 1.5 GB (PyTorch CPU,
   OpenCV, Ultralytics, LaMa). Use that Python for every command below.
3. `python kit.py doctor`. ffmpeg missing: offer `winget install Gyan.FFmpeg` / `brew install ffmpeg` /
   `sudo apt install ffmpeg`, and ask first. The YOLO (about 120 MB) and LaMa (about 200 MB) weights download on the
   first cut; say so.
4. Big files: `build/` holds about 1 GB per photo. If the disk is short, set `SQUEEZE_BUILD` and `SQUEEZE_OUT` to a
   bigger drive.

## The three questions

**Question 1 of 3: the photo.** What works (say it in these words):
- a street seen **along its length**, from a footbridge, a window or at eye level, with the far end visible;
- shop signs or facades on both sides;
- people, bikes or cars on it **with their feet visible**, not cut off by the bottom edge, not packed into one blob;
- vertical, or wide enough to crop a 9:16 slice; at least about 1080x1920 after the crop (bigger is better: the 3D
  close-ups magnify it).
Their own photo, a free one (Unsplash, Wikimedia Commons CC0) or an AI still. If it is an AI still with signage, warn
that the signs may be fake letters.
Then run `python kit.py new PHOTO --name NAME` and **look at `build/NAME/crop_check.jpg`**. If the street or the
signs are off-centre, move the crop with `--x` (0 left … 1 right) or `--y` and run `new` again. Show them the crop
only if it cuts something they may care about.

**Question 2 of 3: the ground colour.** Default cream `#efe3d3`. Offer three more picked from their photo (sample the
dominant light and dark tones of `build/NAME/src.png`: a light tint of its main colour, a near-black, a paper white)
and "your brand colour". Set it: `python kit.py set NAME bg efe3d3`.

**Question 3 of 3: music.** Their own track (a file: wav, mp3, m4a), or silent. With a track you choose the
excerpt so a lift in the music (a drop, a chorus coming in) lands at 2.53 s, when the street falls into 3D. Silent:
hand them the cue sheet (`out/NAME_cues.csv`) instead. Only use music they own or have a licence for; do not pull a
commercial song for a public post.

## Step 2: the cut (under a minute on a laptop CPU, plus the first-time model downloads)

`python kit.py cut NAME`. Then **look at `build/NAME/seg_debug.png`**: each person or vehicle has a box and a red
foot dot. Problems and fixes:
- People merged into one blob, or a crowd too dense to stand apart: the diorama will show a wall of cut-outs. Tell the
  user; a sparser photo works better.
- Nobody found: the line-up beat is empty. Say so and offer another photo.
- Signs, mannequins or posters detected as people: usually harmless; mention it only if it looks wrong in the stills.

## Step 3: check the geometry (the step that decides quality)

`python kit.py geometry NAME` guesses the street and writes `build/NAME/geo_check.jpg`. **Open it and check:**

- **Red dot** = where the street vanishes; **cyan line** = horizon. The red dot must sit where the lines along the
  street (kerbs, roof lines, shop fronts, tiles) meet, usually at the far end of the street, near the heads of
  distant people when the photo was taken standing. Light-blue lines are the ones the guess used. The guess leans
  towards whichever facade has the most straight lines, so it can be 50-100 px off: zoom into the far end of the
  street (draw a 100 px grid on `image.png`) and set it by eye when in doubt.
- **Green lines** = where the building fronts meet the ground on each side. The guess only puts them just outside the
  outermost feet, which is too narrow when people walk in the middle. Move each one to the foot of the shop fronts,
  **outside every person**. Stalls, bikes, signs on stands and goods along the fronts belong to the wall side: put
  the line at their front edge, so they fold away with the wall instead of lying on the street as a smear.
- **Magenta line** = the far end kept in 3D (80 m). Leave it unless the street ends sooner (a wall, a turn): then put
  it at the bottom of that end.
- The number above each person is the camera height that person implies; they should roughly agree.
  `cam` at the bottom is the median.

Fix any number and rerun (others are kept): `python kit.py geometry NAME --vp 540,1100 --base-l 1500 --base-r 1460
--far-v 1130 --cam-h 1.7`. All values are pixels in the 1080x1920 frame (`--base-l` = the height where the left
ground line hits the left edge; it may be more than 1920 when the line leaves through the bottom).

What the renderer does on its own, so you don't fight it: the camera's swing round the street follows the photo's
crowd (the median of the feet), and the far part of the street, where the photo had too few pixels of ground, fades
out once the walls are down. A photo taken standing (camera height 1.5-2.5 m) gives a shorter street sheet than one
taken from above (6-10 m); that is expected.

## Step 4: stills (under a minute)

`python kit.py stills NAME` renders eight key frames into `build/NAME/preview.jpg`: the strip, opening, the full
photo, folding, the line, the reveal, the depth, climbing back. **Look at it before showing it.** Check:
- frame 3 (full photo) equals the photo;
- frames 4-5: the walls fold away cleanly, the sky goes, no big slabs of facade lying on the street;
- frames 6-7: people stand on the ground, not floating or sunk; no giant cut-out in front of the camera;
- a dark night sky dissolves as grey shards while the walls fold: expected, it passes in half a second;
- no hole-shaped smudge where a person stood (LaMa misses): mention it if it is large.
Fix the geometry if something is off (most problems are the green lines or the red dot), rerun the stills. Then show
the user the preview with one line per frame and ask for a go.

## Step 5: render

`python kit.py render NAME` (60 fps; `--fps 30` halves the time). Tell them the time first: about 2 frames per
second on a desktop CPU (780 frames took 6.5 min in testing), slower on a laptop. Output `out/NAME_60fps.mp4` and `out/NAME_cues.csv`.

## Step 6: music

`python kit.py score NAME TRACK` finds the biggest lift in energy and lands it on 2.53 s. If you know the track's
beats or sections (from the user, or a beat tracker), pass the exact second instead: `--start S`, where S = the
track second of the hit minus 2.53, ideally a downbeat. The video stream is copied untouched. It mixes to -14 LUFS,
true peak under -1.5 dBTP, fades out over the last 0.6 s, and prints an audit; it must say `PASS` (loudness within
1 LU, no clipped samples). Output `out/NAME_60fps_music.mp4`.

## Step 7: hand over

Give them the files, what is in each, and one line on what they could change next (another photo, colour, a
different part of the track). Do not post anything for them.

## Command reference

```
python kit.py doctor
python kit.py new PHOTO --name NAME [--x 0.5 --y 0.5]
python kit.py set NAME bg efe3d3        # or: set NAME fps 30
python kit.py cut NAME
python kit.py geometry NAME [--vp X,Y --base-l Y --base-r Y --far-v Y --cam-h M]
python kit.py stills NAME
python kit.py render NAME [--fps 60]
python kit.py score NAME TRACK [--start S]
python kit.py all PHOTO --name NAME [--track TRACK]    # no checks in between: only for a photo you already know works
```

Files in `build/NAME/`: `src.png` (the crop), `image.png` (1080x1920), `sprites/` and `sprites.json` (cut-outs and
feet), `plate_lama.png` (street without people), `hi/` (full-resolution textures), `rank_x.npy` (seam order),
`geometry.json`, the check pictures, `preview.jpg`.
