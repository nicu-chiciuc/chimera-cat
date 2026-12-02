"""The motion track beside the video, to judge by eye and ear: `report/motion/preview.mp4` and
`report/motion/moments.png`.

Right: a plain drawing driven only by `src/cat/motion-track.generated.json` and
`src/cat/motion-shapes.generated.json`. The head's rings, the eyes, nose and mouth are taken
from the cat's base pose, the mouth and lids blended to the track's values, then turned by the
track's yaw, pitch and roll and placed by its framing, so it lands where the kitten is. Lines
turn grey where a measure's confidence is under 0.5. Left: the video's frame. The video's own
sound goes under it.
"""
import json
import subprocess

import cv2
import numpy as np

from common import REPO, REPORT, VIDEO
from motion_common import N, colour, rot

OUT = REPORT / "motion"
S, SS = 480, 4
SRC = REPO / "src" / "cat"
BLUE, DIM, WARM, GREY = (242, 182, 79), (140, 95, 31), (120, 200, 255), (110, 110, 110)


def load():
    track = json.loads((SRC / "motion-track.generated.json").read_text())
    doc = json.loads((SRC / "motion-shapes.generated.json").read_text())
    shapes = {g["name"]: [np.array(l).reshape(-1, 3) for l in g["lines"]] for g in doc["groups"]}
    wire = json.loads((SRC / "cat-wire.json").read_text())
    groups = {g["name"]: [np.array(l["p"]).reshape(-1, 3) for l in g["lines"]] for g in wire["groups"]}
    head = [r[r[:, 1] > -4.6] for r in groups["rings"][::2] + groups["meridians"] + groups["profile"]]
    return track, (shapes, doc["meta"]), dict(head=[h for h in head if len(h) > 1], nose=groups["nose"])


def between(keys, at, v):
    """piecewise linear through the shapes `keys` placed at `at`, extrapolated past the last"""
    j = int(np.clip(np.searchsorted(at, v) - 1, 0, len(at) - 2))
    t = (v - at[j]) / (at[j + 1] - at[j])
    return keys[j] + (keys[j + 1] - keys[j]) * t


def mouth_lines(shapes, m):
    """the mouth at opening m: rest -> half -> open, point for point"""
    S, meta = shapes
    at = [0.0, meta["mouth.half"]["at"], meta["mouth.open"]["at"]]
    out = [between([S[f"mouth.{k}"][li] for k in ("rest", "half", "open")], at, m) for li in (0, 1)]
    teeth = []
    if m > 0.4:
        wide = S["mouth.open"][0]
        for T, a in zip(S["mouth.open.teeth"], meta["mouth.open.teeth"]["anchors"]):
            # each tooth rides on its outline point
            teeth.append(T + (out[0][a] - wide[a]))
    return out, teeth


def eye_lines(shapes, side, o):
    """shut -> squint -> rest, point for point"""
    S, meta = shapes
    keys = [S[f"eye.{side}.{k}"][0] for k in ("shut", "squint", "rest")]
    return between(keys, [0.0, meta[f"eye.{side}.squint"]["at"], 1.0], o)


def draw(track, shapes, geo, i, size=S):
    img = np.zeros((size * SS, size * SS, 3), np.uint8)
    T = {k: v[i] for k, v in track.items() if isinstance(v, list) and len(v) == track["frames"]}
    R = rot(T["yaw"], T["pitch"], T["roll"])
    k = T["size"] * size / 10
    c = np.array([T["x"], T["y"]]) * size

    def px(P):
        Q = np.asarray(P) @ R.T
        return np.int32(np.column_stack([c[0] + k * Q[:, 0], c[1] - k * Q[:, 1]]) * SS)

    def line(P, col, w=1, closed=False):
        cv2.polylines(img, [px(P)], closed, col, max(1, int(w * SS)), cv2.LINE_AA)

    pc = BLUE if T["conf_pose"] >= 0.5 else GREY
    for h in geo["head"]:
        line(h, tuple(int(v * 0.55) for v in (DIM if T["conf_pose"] >= 0.5 else GREY)))
    for n in geo["nose"]:
        line(n, pc, 1.2)
    o = np.zeros(3)
    for ax, col in ((np.array([3.0, 0, 0]), (80, 80, 255)), (np.array([0, 3.0, 0]), (80, 255, 80)), (np.array([0, 0, 6.5]), (255, 160, 60))):
        line(np.stack([o, ax]), col, 1.5)
    ec = WARM if T["conf_eyes"] >= 0.5 else GREY
    for side, key in (("right", "eye_r"), ("left", "eye_l")):
        line(eye_lines(shapes, side, T[key]), ec, 1.4, True)
    mc = WARM if T["conf_mouth"] >= 0.5 else GREY
    (outline, inside), teeth = mouth_lines(shapes, T["mouth"])
    line(outline, mc, 1.4, True)
    line(inside, tuple(int(v * 0.6) for v in mc), 1.0, True)
    for t in teeth:
        line(t, (235, 235, 235), 1.0, True)
    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return out, T


def label(im, T, i):
    rows = [f"{i / 30:5.2f} s  frame {i + 1}  shot {T['shot']}",
            f"mouth {T['mouth']:.2f}  eyes {T['eye_l']:.2f} {T['eye_r']:.2f}",
            f"yaw {T['yaw']:+.0f}  pitch {T['pitch']:+.0f}  roll {T['roll']:+.0f}",
            f"conf mouth {T['conf_mouth']:.1f} eyes {T['conf_eyes']:.1f} pose {T['conf_pose']:.1f}"]
    for r, s in enumerate(rows):
        cv2.putText(im, s, (8, 20 + 18 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)


def video_frame(i):
    im = colour(min(i + 1, N))
    return im if im is not None else np.zeros((S, S, 3), np.uint8)


def moments(track):
    """about 16 frames (0-based): every shot's middle and the measures' extremes"""
    n = track["frames"] - 1
    a = lambda k: np.array(track[k][:n])
    pick = set()
    cuts = [c - 1 for c in track["cuts"]] + [n - 1]
    for s in range(len(cuts) - 1):
        pick.add((cuts[s] + cuts[s + 1]) // 2)
    pick.add(int(np.argmax(a("mouth"))))
    pick.add(468)  # the frowning squint
    pick.add(int(np.argmin(a("yaw"))))
    pick.add(int(np.argmax(a("yaw"))))
    pick.add(int(np.argmax(a("pitch"))))
    pick.add(int(np.argmin(a("pitch"))))
    pick.add(int(np.argmax(np.abs(a("roll")))))
    half = np.abs(a("eye_l") - 0.5) + np.abs(a("eye_r") - 0.5)
    pick.add(int(np.argmin(half)))
    pick = sorted(pick)
    while len(pick) > 16:
        gaps = np.diff(pick)
        del pick[int(np.argmin(gaps)) + 1]
    return pick


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    track, shapes, geo = load()
    n = track["frames"]
    ff = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * S}x{S}", "-r", "30", "-i", "-",
         "-i", str(VIDEO), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "copy", str(OUT / "preview.mp4")],
        stdin=subprocess.PIPE)
    for i in range(n):
        d, T = draw(track, shapes, geo, i)
        label(d, T, i)
        ff.stdin.write(np.hstack([video_frame(i), d]).tobytes())
    ff.stdin.close()
    ff.wait()
    tiles = []
    for i in moments(track):
        d, T = draw(track, shapes, geo, i, 300)
        v = cv2.resize(video_frame(i), (300, 300), interpolation=cv2.INTER_AREA)
        cv2.putText(v, f"{i / 30:.2f} s  f{i + 1}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1, cv2.LINE_AA)
        rows = [f"m {T['mouth']:.2f} e {T['eye_l']:.2f}/{T['eye_r']:.2f}", f"y {T['yaw']:+.0f} p {T['pitch']:+.0f} r {T['roll']:+.0f}"]
        for r, s in enumerate(rows):
            cv2.putText(d, s, (6, 16 + 16 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1, cv2.LINE_AA)
        tiles.append(np.vstack([v, d]))
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(OUT / "moments.png"), np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)]))
    print(OUT / "preview.mp4", OUT / "moments.png")


if __name__ == "__main__":
    main()
