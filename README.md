# Squeeze

**An agentic motion template (AMT): give your AI agent a street photo, get this 13-second loop back.**
The street squeezes sideways until only the shop signs are left. Then it folds flat like a pop-up book, every
person on it stands on one line, and the line opens into a paper diorama you fly through. Then it all stands back up.

<p>
  <img src="docs/tokyo.jpg" width="720" alt="Tokyo: eight frames from the loop">
</p>
<p>
  <img src="docs/ueno-night.jpg" width="720" alt="A night street in Ueno, from a free photo: eight frames from the loop">
</p>

## Make your own in one message

Open **Claude Code**, **Codex**, **Cursor** or any coding agent in an empty folder and say:

> Clone https://github.com/amirmushichge/squeeze-kit, read it and make it with my photo: [your photo]

The agent follows [AGENTS.md](AGENTS.md). It will:

1. **Check your computer** and ask before installing anything.
2. **Ask you three things:**
   - your street photo (it tells you what kind works best);
   - the background colour;
   - your music track, or none.
3. **Check its own work** at each step (the crop, who it found in the photo, how it reads the street in 3D) and show
   you eight preview frames.
4. **Render** the video and put your track under it, mixed to the loudness Instagram, TikTok and X expect.

## What kind of photo works

- A street seen along its length, with the far end visible: from a footbridge, a window, or standing in it.
- Signs or shop fronts on both sides.
- People, bikes or cars with their feet visible, a little apart from each other.
- Vertical, or wide enough to cut a 9:16 slice from. Bigger is better: the camera gets close.

## What you get

- `NAME_60fps.mp4`: 1080x1920, 60 fps, 13 s, loops cleanly.
- `NAME_60fps_music.mp4`: the same with your track, the music's lift landing as the street falls into 3D.
- `NAME_cues.csv`: what happens at which second, if you would rather score it yourself.

## You'll need

- Python 3.10+ and ffmpeg.
- About 2 GB for the Python packages and models, and 1 GB per photo while it works.
- No GPU. On our test PC (CPU only) one photo took about 8 minutes from photo to finished video: under a minute to cut, 6.5 minutes to render.

## Without an agent

```bash
python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt   # Windows: .venv\Scripts\python
python kit.py doctor
python kit.py new my-street.jpg --name my-street
python kit.py cut my-street
python kit.py geometry my-street        # then look at build/my-street/geo_check.jpg
python kit.py stills my-street          # build/my-street/preview.jpg
python kit.py render my-street
python kit.py score my-street my-track.wav
```

## How it works

No video model. Everything is code you can read:
- `segment.py` finds people and vehicles (YOLO11x-seg) and cuts them out.
- `inpaint.py` and `hires.py` paint the street behind them (LaMa) at full resolution.
- `carve.py` works out which pixels go first when the photo gets narrower (seam carving), so the signs survive.
- `geometry.py` reads the photo as a street in 3D: where it vanishes, where the walls meet the ground, how high the
  camera was (from the people in it).
- `street3d.py`, `phase3d.py` and `render.py` fold the walls, fly the camera and draw every frame.
- `score.py` picks the part of your track, cuts it to the picture and checks the mix.

## License

- **Code:** GPL-3.0.
- **The Ueno demo photo:** "Ameya-Yokocho shopping street entrance" by DLKR, CC0, Wikimedia Commons.
- **Your videos are yours.**

Built by [Amir Mushich](https://amirmushich.com).
