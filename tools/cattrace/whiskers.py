"""The right-hand whiskers. On the front still they are white on the white muzzle and cannot be
seen; around frame 195 (same pose, eyes open, mouth closed) they cross the ginger cheek. Trace the
bright ridges on the viewer's right of that still and carry them onto the front still by the eye
centres. Writes work/whiskers_right.json (front still px)."""
import cv2
import numpy as np
from skimage.filters import sato

from common import WORK, load_json, ref, save_json
from regions import segment
from trace import eye_centres
from vec import skeleton_paths


def ridges(img, seg):
    """thin bright ridges on the right cheek, on the unfiltered grey (the segmenter's blur erases them),
    each long, gently curved and running across more than down, fitted with a smooth curve"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    rid = sato(g, sigmas=[1.0, 1.5], black_ridges=False)
    H, W = g.shape
    yy, xx = np.mgrid[0:H, 0:W]
    gap = seg["eye_x"][1] - seg["eye_x"][0]
    nb = seg["nose_bottom"]
    zone = (xx > seg["mid_x"] + 0.3 * gap) & (yy > nb - 0.3 * gap) & (yy < nb + 0.5 * gap)
    b = (rid > 0.35 * rid[zone].max()) & zone
    out = []
    for p in skeleton_paths(b, 15):
        d = p[-1] - p[0]
        length = np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))
        if length < 30 or np.linalg.norm(d) < 0.85 * length or abs(d[1]) > 0.7 * abs(d[0]):
            continue
        t = np.linspace(0, 1, len(p))
        cx, cy = np.polyfit(t, p[:, 0], 2), np.polyfit(t, p[:, 1], 2)
        tt = np.linspace(0, 1, max(3, int(length / 6)))
        out.append(np.stack([np.polyval(cx, tt), np.polyval(cy, tt)], 1))
    return out


def main():
    img = ref("whiskers")
    seg = segment(img, 1.0)
    a = eye_centres(seg)
    b = np.array(load_json(WORK / "trace2d.json")["meta"]["eye_centres"])
    # similarity from the eye pair: scale, rotation and shift
    da, db = a[1] - a[0], b[1] - b[0]
    s = np.linalg.norm(db) / np.linalg.norm(da)
    th = np.arctan2(db[1], db[0]) - np.arctan2(da[1], da[0])
    R = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    t = b.mean(0) - a.mean(0) @ R.T
    right = [p @ R.T + t for p in ridges(img, seg)]
    save_json(WORK / "whiskers_right.json", [np.round(p, 2).tolist() for p in right])
    print(f"{len(right)} right-hand whiskers, registration scale {s:.3f} rotation {np.degrees(th):.2f} deg")


if __name__ == "__main__":
    main()
