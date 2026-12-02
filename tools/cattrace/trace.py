"""Final 2D trace: the front close-up gives the head; the wide shot, registered to it by the eyes,
fills in what the close-up crops (body, an ear tip). Writes work/trace2d.json in front-reference px."""
import gc

import cv2
import numpy as np

from scipy import ndimage as ndi

import trace2d
from common import WORK, ref, save_json
from regions import disk, segment
from vec import clean, mask_contours, skeleton_paths

WIDE_SCALE = 0.36  # wide-shot px per front-reference px, roughly (only sizes the filters)


def split_where(lines, keep):
    """Split polylines into runs whose points satisfy keep(p) -> bool array; drop runs under 3 points."""
    out = []
    for p in lines:
        k = keep(p)
        start = None
        for i, v in enumerate(list(k) + [False]):
            if v and start is None:
                start = i
            elif not v and start is not None:
                if i - start >= 3:
                    out.append(p[start:i])
                start = None
    return out


def off_border(lines, W, H, m=4):
    return split_where(lines, lambda p: (p[:, 0] > m) & (p[:, 0] < W - 1 - m) & (p[:, 1] > m) & (p[:, 1] < H - 1 - m))


def eye_centres(seg):
    return np.array([np.argwhere(e).mean(0)[::-1] for e in sorted(seg["eye_list"], key=lambda e: np.argwhere(e)[:, 1].mean())])


def front_head(img):
    la = trace2d.lineart(img)[0]["edges"]
    gc.collect()
    g, seg = trace2d.mixed(img, line_paths=la, mark_source="lineart")
    H, W = seg["fg"].shape
    g["markings"] = [p for p in g["markings"] if p[:, 1].mean() < seg["nose_bottom"]]
    # pale patches above the nose (eye rings, forehead stripes) join the markings; the muzzle is its own
    gap = seg["eye_x"][1] - seg["eye_x"][0]
    g["markings"] += [p for p in g.pop("muzzle") if p[:, 1].mean() < seg["eye_y"] + 0.15 * gap]
    # the muzzle's outer edge only: fill it together with the nose and mouth, then drop what runs along them
    m = ndi.binary_fill_holes(seg["muzzle"] | seg["nose"] | seg["mouth"])
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, disk(12)).astype(bool)
    feat = cv2.dilate((seg["nose"] | seg["mouth"]).astype(np.uint8), disk(10)).astype(bool)
    g["muzzle"] = split_where(mask_contours(m, 8, 150, 6), lambda p: ~feat[np.clip(p[:, 1].astype(int), 0, H - 1), np.clip(p[:, 0].astype(int), 0, W - 1)])
    g["ears"] = mask_contours(seg["ears"], 3, 40, 5)
    for k in g:
        g[k] = off_border(g[k], W, H)
    # the head's edge is the longest run; short ones are the glow on the right cheek
    g["outline"] = [max(g["outline"], key=len)]
    return g, seg


def near(lines, ref_lines, d):
    """Mask function: points within d px of any point of ref_lines."""
    from scipy.spatial import cKDTree

    pts = np.vstack(ref_lines) if ref_lines else np.zeros((1, 2)) + 1e9
    tree = cKDTree(pts)
    return lambda p: tree.query(p)[0] < d


def wide_body(img, front_seg, front_outline):
    seg = segment(img, WIDE_SCALE)
    a, b = eye_centres(seg), eye_centres(front_seg)
    s = np.linalg.norm(b[1] - b[0]) / np.linalg.norm(a[1] - a[0])
    t = b.mean(0) - s * a.mean(0)
    T = lambda p: p * s + t
    H, W = front_seg["fg"].shape
    outside = lambda p: (p[:, 0] < 2) | (p[:, 0] > W - 3) | (p[:, 1] > H - 3) | (p[:, 1] < 2)
    # the outline also fills where the close-up's own outline was cut at its border
    covered = near(None, front_outline, 30)
    rim = lambda p: (np.minimum(np.minimum(p[:, 0], W - p[:, 0]), np.minimum(p[:, 1], H - p[:, 1])) < 70) & ~covered(p)
    st = 1 / s
    outline = [T(p) for p in mask_contours(seg["fg"], 4 * st * 2, 60 * st, 6 * st)]
    wh, ww = seg["fg"].shape
    outline = split_where(outline, lambda p: ~(((p - t) / s)[:, 1] > wh - 4))  # drop the wide frame's own bottom edge
    la = trace2d.lineart(img)[0]["edges"]
    gc.collect()
    fg_in = cv2.erode(seg["fg"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    inside = lambda p: fg_in[np.clip(p[:, 1].astype(int), 0, wh - 1), np.clip(p[:, 0].astype(int), 0, ww - 1)]
    strokes = [T(p) for p in split_where(la, inside)]
    ears = [T(p) for p in mask_contours(seg["ears"], 1.5, 15, 2)]
    g = {
        "outline": split_where(outline, lambda p: outside(p) | rim(p)),
        "body": [p for p in split_where(strokes, outside) if len(p) >= 4],
        "ears": split_where(ears, outside),
    }
    return g, dict(scale=s, shift=t.tolist())


def mirror_fill(lines, mid_x, W, d=40):
    """Where the frame cut one side, borrow the other side mirrored about the face's midline."""
    covered = near(None, lines, d)
    mirrored = [np.column_stack([2 * mid_x - p[:, 0], p[:, 1]]) for p in lines]
    return split_where(mirrored, lambda p: ~covered(p) & ((p[:, 0] > W - 80) | (p[:, 0] < 80)))


def main():
    head, seg = front_head(ref("front"))
    body, reg = wide_body(ref("wide"), seg, head["outline"])
    groups = {k: list(v) for k, v in head.items()}
    for k, v in body.items():
        groups.setdefault(k, []).extend(v)
    W = seg["fg"].shape[1]
    head_lines = lambda k: [p for p in groups[k] if p[:, 1].mean() < 1000]
    for k in ("outline", "ears"):
        others = near(None, [p for g in groups.values() for p in g], 25)
        fill = split_where(mirror_fill(head_lines(k), seg["mid_x"], W), lambda p: ~others(p))
        groups[k] += [p for p in fill if p[:, 1].max() < 1000 and len(p) >= 10]
    meta = dict(eye_centres=eye_centres(seg).tolist(), mid_x=float(seg["mid_x"]), eye_y=float(seg["eye_y"]), nose_bottom=float(seg["nose_bottom"]), wide=reg, size=list(seg["fg"].shape))
    save_json(WORK / "trace2d.json", {"meta": meta, "groups": {k: [np.round(p, 2).tolist() for p in v if len(p) >= 3] for k, v in groups.items()}})
    np.save(WORK / "fg_front.npy", seg["fg"])
    for k, v in groups.items():
        print(k, len(v), sum(len(p) for p in v))
    print("wide registration", reg)


if __name__ == "__main__":
    main()
