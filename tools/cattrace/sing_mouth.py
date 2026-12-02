"""How open the kitten's mouth is in each video frame: `work/sing/mouth.json`.

The nose is found by template matching at many scales (a crop of the front close-up), which gives
its place and the zoom. The mouth is the very dark area in a box under the nose, sized by the zoom,
so the measure is the same in the close-ups, the wide shot and the turned head:
`open` is the dark area over the nose's width squared, `height` the dark run's height over it.
Frames where the nose match is weak (`score` under 0.93: the turned head) are flagged `sure: false`.
Writes `report/sing/mouth-check.png`: the box and the dark pixels on a sample of frames.
"""
import cv2
import numpy as np

from common import FRAMES, REPORT, WORK, save_json

OUT = WORK / "sing" / "mouth.json"
N = len(list(FRAMES.glob("f*.png")))
# the nose in frame 33 (480 px): this crop is the template, NOSE_W px wide at scale 1
TPL = (slice(255, 335), slice(205, 300))
NOSE_W = 95
SCALES = np.geomspace(0.25, 1.35, 48)
# the mouth box, in nose widths from the template's centre
BOX_X, BOX_Y = (-0.75, 0.75), (0.42, 1.75)
DARK = 70
SURE = 0.93


def gray(i):
    return cv2.imread(str(FRAMES / f"f{i:04d}.png"), cv2.IMREAD_GRAYSCALE)


def find_nose(g, tpl):
    best = (-1.0, 1.0, 0.0, 0.0)
    for s in SCALES:
        t = cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        r = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx > best[0]:
            best = (float(mx), float(s), loc[0] + t.shape[1] / 2, loc[1] + t.shape[0] / 2)
    return best


def box(cx, cy, w, shape):
    x0, x1 = int(cx + BOX_X[0] * w), int(cx + BOX_X[1] * w)
    y0, y1 = int(cy + BOX_Y[0] * w), int(cy + BOX_Y[1] * w)
    return max(0, x0), min(shape[1], x1), max(0, y0), min(shape[0], y1)


def measure(g, cx, cy, s):
    w = NOSE_W * s
    x0, x1, y0, y1 = box(cx, cy, w, g.shape)
    roi = cv2.GaussianBlur(g[y0:y1, x0:x1], (3, 3), 0)
    # dark against the muzzle's white fur: the mid shots are lit lower, with shadowed fur under the chin
    dark = (roi < np.clip(DARK * np.percentile(roi, 90) / 175, 35, DARK)).astype(np.uint8)
    # the mouth: the dark blobs, without specks smaller than a fiftieth of the nose
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    keep = np.zeros_like(dark)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= w * w / 400:
            keep[lab == k] = 1
    cols = keep.sum(0)
    height = float(np.percentile(cols[cols > 0], 80)) / w if (cols > 0).any() else 0.0
    return float(keep.sum()) / (w * w), height, (x0, x1, y0, y1), keep


def main():
    tpl = gray(33)[TPL]
    rows, sample = [], []
    for i in range(1, N + 1):
        g = gray(i)
        score, s, cx, cy = find_nose(g, tpl)
        area, height, b, keep = measure(g, cx, cy, s)
        rows.append({"frame": i, "t": (i - 1) / 30, "score": round(score, 3), "scale": round(s, 3), "nose": [round(cx, 1), round(cy, 1)], "open": round(area, 4), "height": round(height, 4), "sure": score >= SURE})
        if i % 12 == 1:
            sample.append((i, b, keep, area))
    save_json(OUT, rows)
    tiles = []
    for i, (x0, x1, y0, y1), keep, area in sample:
        im = cv2.imread(str(FRAMES / f"f{i:04d}.png"))
        im[y0:y1, x0:x1][keep > 0] = (255, 0, 255)
        cv2.rectangle(im, (x0, y0), (x1, y1), (0, 200, 0), 2)
        cv2.putText(im, f"{i} {area:.3f}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        tiles.append(cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA))
    while len(tiles) % 10:
        tiles.append(np.zeros_like(tiles[0]))
    (REPORT / "sing").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(REPORT / "sing" / "mouth-check.png"), np.vstack([np.hstack(tiles[r:r + 10]) for r in range(0, len(tiles), 10)]))
    sure = sum(r["sure"] for r in rows)
    print(f"{OUT}: {len(rows)} frames, {sure} with a sure nose; open 0..{max(r['open'] for r in rows):.3f}")


if __name__ == "__main__":
    main()
