"""Paths and small helpers shared by the cattrace scripts. The bulk inputs and outputs live in
the folder named by CAT_DATA (README.md), never in the checkout."""
import json
import os
from pathlib import Path

import cv2
import numpy as np

if not os.environ.get("CAT_DATA"):
    raise SystemExit("set CAT_DATA to the folder of the bulk inputs (video/cat.mp4, frames/, work/)")
DATA = Path(os.environ["CAT_DATA"])
VIDEO = DATA / "video" / "cat.mp4"
FRAMES = DATA / "frames"
WORK = DATA / "work"
REPORT = DATA / "report"
REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "src" / "cat" / "cat-lines.json"

# reference stills: name -> (centre frame, first, last) of a still stretch (1-based frame numbers)
STILLS = {
    "front": (33, 29, 37),  # 1.1 s: close-up, eyes open, mouth closed, straight on
    "wide": (6, 1, 12),  # 0.2 s: whole cat sitting
    "turned": (575, 571, 580),  # 19.2 s: head turned down and to the cat's right
    "whiskers": (195, 191, 199),  # 6.5 s: as front, with the right-hand whiskers showing on the cheek
}
UP = 2  # references are upscaled by this factor


def frame(i):
    return cv2.imread(str(FRAMES / f"f{i:04d}.png"))


def ref(name):
    return cv2.imread(str(WORK / f"ref_{name}.png"))


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj))


def load_json(path):
    return json.loads(Path(path).read_text())


def resample(pts, step):
    """Resample an (n, d) polyline to roughly even spacing `step`."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] == 0:
        return pts[:1]
    n = max(2, int(round(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, k]) for k in range(pts.shape[1])], 1)


def smooth(pts, sigma, closed=False):
    """Gaussian smoothing along a polyline (ends pinned when open)."""
    from scipy.ndimage import gaussian_filter1d

    pts = np.asarray(pts, float)
    if len(pts) < 4 or sigma <= 0:
        return pts
    if closed:
        return gaussian_filter1d(pts, sigma, axis=0, mode="wrap")
    out = gaussian_filter1d(pts, sigma, axis=0, mode="nearest")
    out[0], out[-1] = pts[0], pts[-1]
    return out
