"""The final round's sheets and checks (final.sh runs them), into report/final/.
  $PY final.py --moments                 the 16 moments of report/motion/moments.png, 0-based frames, comma separated
  $PY final.py perform DIR               perform-moments.png: each moment's video frame above DIR/m<frame>.png
  $PY final.py cameras DIR NAMES FRAMES  camera-options.png: a row per camera, DIR/<name>-<frame>.png
  $PY final.py check MP4 DIR NAME X0     frames of MP4 at the given frames against DIR/<name><frame>.png, cropped at x X0
  $PY final.py left MP4 FRAMES           the side by side's left half against the video's frames (and their neighbours)
  $PY final.py sheet MP4 OUT             about 16 frames of MP4, evenly spaced, as one sheet
"""
import json
import subprocess
import sys

import cv2
import numpy as np

import motion_preview as mp
from common import FRAMES, REPO, REPORT

OUT = REPORT / "final"
TRACK = REPO / "src" / "cat" / "motion-track.generated.json"
TILE = 300
PITCH = 24  # the page's soft limit on pitch (src/cat/perform.ts)


def track():
    return json.loads(TRACK.read_text())


def put(im, rows, colour=(210, 210, 210), y0=18):
    for r, s in enumerate(rows):
        cv2.putText(im, s, (6, y0 + 16 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1, cv2.LINE_AA)


def grid(tiles, per_row):
    while len(tiles) % per_row:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[r:r + per_row]) for r in range(0, len(tiles), per_row)])


def video(i):
    im = cv2.imread(str(FRAMES / f"f{min(i + 1, mp.N):04d}.png"))
    return cv2.resize(im, (TILE, TILE), interpolation=cv2.INTER_AREA)


def perform(d):
    T = track()
    tiles = []
    for i in mp.moments(T):
        v = video(i)
        put(v, [f"{i / 30:.2f} s  f{i + 1}"], (0, 0, 200))
        r = cv2.resize(cv2.imread(f"{d}/m{i:04d}.png"), (TILE, TILE), interpolation=cv2.INTER_AREA)
        p = T["pitch"][i]
        put(r, [f"m {T['mouth'][i]:.2f} e {T['eye_l'][i]:.2f}/{T['eye_r'][i]:.2f}",
                f"y {T['yaw'][i]:+.0f} p {p:+.0f}->{PITCH * np.tanh(p / PITCH):+.0f} r {T['roll'][i]:+.0f}"])
        tiles.append(np.vstack([v, r]))
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "perform-moments.png"), grid(tiles, 8))
    print(OUT / "perform-moments.png")


def cameras(d, names, frames):
    rows = []
    for n in names.split(","):
        label, _, _ = n.partition(":")
        tiles = [video(int(f)) for f in frames.split(",")] if not rows else []
        if tiles:
            for t, f in zip(tiles, frames.split(",")):
                put(t, [f"{int(f) / 30:.2f} s  f{int(f) + 1}"], (0, 0, 200))
            rows.append(np.hstack(tiles))
        row = []
        for f in frames.split(","):
            im = cv2.resize(cv2.imread(f"{d}/{label}-{int(f):04d}.png"), (TILE, TILE), interpolation=cv2.INTER_AREA)
            put(im, [n.replace(":", "  ")])
            row.append(im)
        rows.append(np.hstack(row))
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "camera-options.png"), np.vstack(rows))
    print(OUT / "camera-options.png")


def frame_of(mp4, i):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-vf", f"select=eq(n\\,{i})", "-vsync", "0", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def check(mp4, d, name, x0, frames):
    worst = 0
    for f in frames:
        src = cv2.imread(f"{d}/{name}{f:04d}.png")
        enc = frame_of(mp4, f)[:, int(x0):]
        # a scaled render (the side by side) is compared with the source scaled the same way
        if enc.shape[:2] != src.shape[:2]:
            src = cv2.resize(src, (enc.shape[1], enc.shape[0]), interpolation=cv2.INTER_AREA)
        src, enc = src.astype(np.float64), enc.astype(np.float64)
        diff = np.abs(enc - src)
        mse = (diff ** 2).mean()
        psnr = 10 * np.log10(255 ** 2 / mse) if mse else float("inf")
        lit = src.max(axis=2) > 40
        print(f"frame {f:3d}: PSNR {psnr:5.1f} dB, mean |d| {diff.mean():.2f}, on the lines mean |d| {diff[lit].mean():.1f}, 99.9% {np.percentile(diff, 99.9):.0f}, max {diff.max():.0f}")
        worst = max(worst, diff.mean())
    return worst


def left(mp4, frames):
    """the side by side's left half against the video's own frame at the same index (the last held)"""
    for f in frames:
        enc = frame_of(mp4, f)
        h = enc.shape[0]
        enc = enc[:, :h].astype(np.float64)
        src = cv2.resize(cv2.imread(str(FRAMES / f"f{min(f + 1, mp.N):04d}.png")), (h, h), interpolation=cv2.INTER_AREA).astype(np.float64)
        others = [np.abs(enc - cv2.resize(cv2.imread(str(FRAMES / f"f{min(max(g + 1, 1), mp.N):04d}.png")), (h, h), interpolation=cv2.INTER_AREA)).mean() for g in (f - 1, f + 1)]
        print(f"frame {f:3d}: mean |d| {np.abs(enc - src).mean():.2f} against video frame {min(f + 1, mp.N)}; against its neighbours {others[0]:.2f}, {others[1]:.2f}")


def sheet(mp4, out, n=16):
    frames = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", mp4], capture_output=True, text=True, check=True).stdout.strip())
    picks = np.linspace(0, frames - 1, n).round().astype(int)
    tiles = []
    for i in picks:
        im = frame_of(mp4, int(i))
        h, w = im.shape[:2]
        im = cv2.resize(im, (int(360 * w / h), 360), interpolation=cv2.INTER_AREA)
        put(im, [f"{i / 30:.2f} s  frame {i}"], (0, 0, 220))
        tiles.append(im)
    cv2.imwrite(out, grid(tiles, 4 if tiles[0].shape[1] <= 400 else 2))
    print(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--moments"]:
        print(",".join(str(i) for i in mp.moments(track())))
    elif a[:1] == ["perform"]:
        perform(a[1])
    elif a[:1] == ["cameras"]:
        cameras(a[1], a[2], a[3])
    elif a[:1] == ["check"]:
        check(a[1], a[2], a[3], a[4], [int(f) for f in a[5].split(",")])
    elif a[:1] == ["left"]:
        left(a[1], [int(f) for f in a[2].split(",")])
    elif a[:1] == ["sheet"]:
        sheet(a[1], a[2])
    else:
        sys.exit(__doc__)
