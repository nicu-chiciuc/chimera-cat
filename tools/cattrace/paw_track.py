"""The kitten's front paws in every frame: `src/cat/paws-track.generated.json`, and the check
pictures `report/paws/mask.png` (every frame's mask, small) and `report/paws/curves.png`.

Whenever the paws show, they are pressed together, toes up, in front of the chest (the clip's
"praying" moments, shots 4, 6 and 7). They read against the ginger fur by colour: grey-brown,
or pale in the close-up, far less saturated than the fur. The mask is every pixel under the chin
that is less saturated than fur and darker than the white background, away from the background's
edge, in blobs darker than that blurred outline (which is just as grey, but paler). Of the blobs
the one reaching highest is the pair;
the striped thing beside them in shot 7 never reaches as high.

Per frame (666, at 30 fps; the video's last frame is repeated, as in the motion track):
- vis 0/1: the pair is in the frame;
- x, y: the tip of the pair (the toes), in units from the head's origin as the head's own scale
  sees it (x right, y up; null when not seen);
- w: the pair's width, units (null when not seen);
- bottom: the frame's lower edge in the same units, so a reader knows how far down an unseen
  paw must be.
The colours the page draws them in are sampled here too: `fur` from the wide shots where the legs
go down in front of the body, `pad` from the paws' own pixels, its tone from their lit side (both
sRGB 0..1 at full brightness, with a tone 0..1).

  python paw_track.py            every frame
  python paw_track.py 140 240    only these frames, printed
"""
import json
import sys

import cv2
import numpy as np

from common import FRAMES, REPO, REPORT, save_json
from motion_common import N

TRACK = REPO / "src" / "cat" / "motion-track.generated.json"
OUT = REPO / "src" / "cat" / "paws-track.generated.json"
V = 480  # frame px
SAT_MAX = 115  # fur is 140 to 170 (OpenCV's 0..255)
VAL_MIN, VAL_MAX = 25, 205  # under the pupil's black, over the white background's edge
BG_EDGE = 12  # px: the blurred outline's width against the background
CHIN = 0.62  # head widths under the head's origin: below this is chest (the chin is at 0.47)
MIN_AREA = 0.3  # unit² of mask for a blob to count
MIN_H = 0.5  # units: a blob's height to count (the close-up shows only the toes)
# a blob's median brightness: the paws are 60 (grey) to 165 (pale, in the close-up), the outline's
# blur against the background 185 and over
BLOB_VAL = 178
# the wide shots' legs, in head widths from the origin: two columns either side of the chest
LEG_BOX = [(-0.42, -0.18, 1.0, 1.5), (0.18, 0.42, 1.0, 1.5)]
WIDE = 0.4  # head size under this: the wide shots


def frame(i):
    return cv2.imread(str(FRAMES / f"f{min(i, N - 1) + 1:04d}.png"))


def mask_of(im, hx, hy, sz):
    """the paw mask: low saturation, mid tones, under the chin, off the background's edge"""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    m = (s < SAT_MAX) & (v > VAL_MIN) & (v < VAL_MAX)
    bg = ((v > 228) & (s < 45)).astype(np.uint8)
    near = cv2.dilate(bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BG_EDGE + 1,) * 2)) > 0
    m &= ~near
    m[: max(0, int(hy + CHIN * sz))] = False
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return m


def measure(i, tr):
    im = frame(i)
    hx, hy, sz = tr["x"][i] * V, tr["y"][i] * V, tr["size"][i] * V
    u = sz / 10  # px per unit
    m = mask_of(im, hx, hy, sz)
    val = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 2]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for k in range(1, n):
        x0, y0, w, h, a = stats[k]
        if a / u**2 < MIN_AREA or h / u < MIN_H or np.median(val[lab == k]) > BLOB_VAL:
            continue
        # the outline's blur where the body meets the frame's side
        if x0 == 0 or x0 + w == V:
            continue
        if best is None or y0 < stats[best][1]:
            best = k
    r = {"i": i, "vis": 0, "x": None, "y": None, "w": None, "bottom": round(-(V - hy) / u, 3), "mask": m, "blob": None}
    if best is None:
        return r
    ys, xs = np.nonzero(lab == best)
    top = np.percentile(ys, 2)
    tip = ys <= top + 0.4 * u
    px, py = xs[tip].mean(), top
    lo, hi = np.percentile(xs, [5, 95])
    r.update(vis=1, x=round(float((px - hx) / u), 3), y=round(float(-(py - hy) / u), 3), w=round(float((hi - lo) / u), 3), blob=(ys, xs))
    return r


def colours(tr, rows):
    """median colour (at full brightness) of the wide shots' legs and of the paws; the legs' median
    tone, and the paws' lit side (their shaded grey would all but vanish in lines on black)"""
    def sample(pix, q):
        pix = np.asarray(pix, float) / 255
        rgb = np.median(pix, 0)[::-1]
        tone = float(np.percentile(pix.max(1), q))
        return {"tone": round(tone, 3), "rgb": [round(float(c / max(rgb.max(), 1e-6)), 3) for c in rgb]}

    legs, pads = [], []
    for i in range(N):
        sz = tr["size"][i] * V
        if tr["size"][i] < WIDE:
            im, hx, hy = frame(i), tr["x"][i] * V, tr["y"][i] * V
            for x0, x1, y0, y1 in LEG_BOX:
                a, b = int(hy + y0 * sz), min(V, int(hy + y1 * sz))
                c, d = int(hx + x0 * sz), int(hx + x1 * sz)
                if b - a > 4 and rows[i]["vis"] == 0:
                    legs.append(im[a:b, c:d].reshape(-1, 3)[::7])
        if rows[i]["blob"] is not None:
            ys, xs = rows[i]["blob"]
            pads.append(frame(i)[ys, xs][::5])
    return sample(np.concatenate(legs), 50), sample(np.concatenate(pads), 90)


def sheet(rows, tr):
    """every frame small with its mask in magenta and the tip marked"""
    tiles = []
    for r in rows:
        im = cv2.resize(frame(r["i"]), (120, 120))
        m = cv2.resize(r["mask"], (120, 120), interpolation=cv2.INTER_NEAREST) > 0
        im[m] = (im[m] * 0.4 + np.array([255, 0, 255]) * 0.6).astype(np.uint8)
        if r["vis"]:
            u = tr["size"][r["i"]] * V / 10
            px = (tr["x"][r["i"]] * V + r["x"] * u) / 4
            py = (tr["y"][r["i"]] * V - r["y"] * u) / 4
            cv2.circle(im, (int(px), int(py)), 4, (0, 200, 0), 2)
        cv2.putText(im, str(r["i"]), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 255), 1)
        tiles.append(im)
    cols = 30
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[k : k + cols]) for k in range(0, len(tiles), cols)])


def curves(rows, tr):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(rows))
    fig, ax = plt.subplots(3, 1, figsize=(16, 8), sharex=True)
    for a in ax:
        for c in tr["cuts"]:
            a.axvline(c - 1, color="0.8", lw=0.8)
    nan = lambda k: np.array([np.nan if r[k] is None else r[k] for r in rows], float)
    ax[0].plot(t, [r["vis"] for r in rows], "k")
    ax[0].set_ylabel("vis")
    ax[1].plot(t, nan("y"), "C0.", ms=3, label="tip y")
    ax[1].plot(t, [r["bottom"] for r in rows], "C3", lw=0.8, label="frame bottom")
    ax[1].set_ylabel("units")
    ax[1].legend()
    ax[2].plot(t, nan("x"), "C1.", ms=3, label="tip x")
    ax[2].plot(t, nan("w"), "C2.", ms=3, label="width")
    ax[2].legend()
    ax[2].set_xlabel("frame")
    plt.tight_layout()
    (REPORT / "paws").mkdir(parents=True, exist_ok=True)
    plt.savefig(REPORT / "paws" / "curves.png", dpi=55)


def main():
    tr = json.loads(TRACK.read_text())
    only = [int(a) for a in sys.argv[1:]]
    if only:
        for i in only:
            r = measure(i, tr)
            print({k: v for k, v in r.items() if k not in ("mask", "blob")})
        return
    rows = [measure(i, tr) for i in range(N)]
    rows.append({**rows[-1], "i": N})  # the sing track's 666th frame repeats the last
    fur, pad = colours(tr, rows[:N])
    out = {
        "version": 1,
        "fps": 30,
        "frames": len(rows),
        "note": "the front paws per frame, measured from the video (tools/cattrace/paw_track.py): pressed together whenever seen; x, y their toes' tip in units from the head's origin at the head's scale, null when out of sight",
        "fur": fur,
        "pad": pad,
        "vis": [r["vis"] for r in rows],
        "x": [r["x"] for r in rows],
        "y": [r["y"] for r in rows],
        "w": [r["w"] for r in rows],
        "bottom": [r["bottom"] for r in rows],
    }
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    (REPORT / "paws").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(REPORT / "paws" / "mask.png"), sheet(rows[:N], tr))
    curves(rows, tr)
    seen = [r["i"] for r in rows if r["vis"]]
    runs, start = [], None
    for k, i in enumerate(seen):
        if start is None:
            start = i
        if k + 1 == len(seen) or seen[k + 1] != i + 1:
            runs.append((start, i))
            start = None
    print(f"{len(seen)} frames with the paws: " + ", ".join(f"{a}-{b}" for a, b in runs))
    print("fur", fur, "pad", pad)


if __name__ == "__main__":
    main()
