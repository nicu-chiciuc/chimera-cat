"""2D tracing methods. Each takes a BGR still and returns {group: [(n, 2) x,y polylines in px]}."""
import cv2
import numpy as np
from skimage.filters import sato

from regions import disk, segment
from vec import clean, mask_contours, skeleton_paths


def canny(img):
    L = cv2.cvtColor(cv2.bilateralFilter(img, 9, 50, 9), cv2.COLOR_BGR2GRAY)
    L = cv2.GaussianBlur(L, (0, 0), 2.5)
    e = cv2.Canny(L, 12, 30)
    return {"edges": clean(skeleton_paths(e, 10), min_len=40)}


def _learned(det, img, thr, res=512, **kw):
    """res: model input size (lineart at 960 px peaks near 14 GB, over this job's memory budget)."""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out = np.asarray(det(rgb, detect_resolution=res, output_type="np", **kw))
    g = out[..., 0] if out.ndim == 3 else out
    g = cv2.resize(g, (img.shape[1], img.shape[0])).astype(np.float32) / 255.0
    return g, g > thr


def lineart(img):
    from controlnet_aux import LineartDetector

    det = LineartDetector.from_pretrained("lllyasviel/Annotators")
    g, b = _learned(det, img, 0.3)
    return {"edges": clean(skeleton_paths(b, 10), min_len=40)}, g


def pidinet(img):
    from controlnet_aux import PidiNetDetector

    det = PidiNetDetector.from_pretrained("lllyasviel/Annotators")
    g, b = _learned(det, img, 0.35)
    return {"edges": clean(skeleton_paths(b, 10), min_len=40)}, g


def teed(img):
    from controlnet_aux import TEEDdetector

    det = TEEDdetector.from_pretrained("fal-ai/teed", filename="5_model.pth")
    g, b = _learned(det, img, 0.35)
    return {"edges": clean(skeleton_paths(b, 10), min_len=40)}, g


def whiskers(img, seg, scale=1.0):
    """Thin bright ridges on the cheeks, each fitted with a smooth curve."""
    L = seg["L"].astype(np.float32) / 255
    rid = sato(L, sigmas=[1.0 * scale, 1.6 * scale], black_ridges=False)
    H, W = L.shape
    yy, xx = np.mgrid[0:H, 0:W]
    gap = seg["eye_x"][1] - seg["eye_x"][0]
    zone = (yy > seg["nose_bottom"] - 0.55 * gap) & (yy < seg["nose_bottom"] + 0.55 * gap) & (np.abs(xx - seg["mid_x"]) > 0.28 * gap)
    face = cv2.dilate((seg["eyes"] | seg["nose"] | seg["mouth"]).astype(np.uint8), disk(8)).astype(bool)
    b = (rid > np.percentile(rid[zone], 96)) & zone & ~face
    out = []
    for p in skeleton_paths(b, int(25 * scale)):
        # whiskers are long, gently curved and run more across than down
        d = p[-1] - p[0]
        length = np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))
        if length < 45 * scale or np.linalg.norm(d) < 0.85 * length or abs(d[1]) > 0.8 * abs(d[0]):
            continue
        t = np.linspace(0, 1, len(p))
        cx, cy = np.polyfit(t, p[:, 0], 2), np.polyfit(t, p[:, 1], 2)
        tt = np.linspace(0, 1, max(3, int(length / (6 * scale))))
        out.append(np.stack([np.polyval(cx, tt), np.polyval(cy, tt)], 1))
    return out


def stroke_whiskers(paths, seg, scale=1.0):
    """Keep strokes that sit in the whisker zone and run long and straight-ish; fit each with a curve."""
    gap = seg["eye_x"][1] - seg["eye_x"][0]
    out = []
    for p in paths:
        c = p.mean(0)
        if not (seg["nose_bottom"] - 0.5 * gap < c[1] < seg["nose_bottom"] + 0.6 * gap and abs(c[0] - seg["mid_x"]) > 0.3 * gap):
            continue
        d = p[-1] - p[0]
        length = np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))
        if length < 40 * scale or np.linalg.norm(d) < 0.85 * length or abs(d[1]) > 0.7 * abs(d[0]):
            continue
        t = np.linspace(0, 1, len(p))
        cx, cy = np.polyfit(t, p[:, 0], 2), np.polyfit(t, p[:, 1], 2)
        tt = np.linspace(0, 1, max(3, int(length / (6 * scale))))
        out.append(np.stack([np.polyval(cx, tt), np.polyval(cy, tt)], 1))
    return out


def mark_strokes(seg, scale=1.0):
    """Fur markings as strokes along the middle of each dark patch (not its outline)."""
    m = cv2.GaussianBlur(seg["marks"].astype(np.float32), (0, 0), 4 * scale) > 0.5
    return clean(skeleton_paths(m, int(15 * scale)), step=6 * scale, sigma=3 * scale, min_len=60 * scale)


def mixed(img, scale=1.0, line_paths=None, mark_source="medial"):
    """Regions for the closed features, smoothed pale edges for the muzzle and eye rings,
    strokes for markings, learned-line strokes for whiskers."""
    g, seg = regions(img, scale)
    pale = seg["pale"]
    from regions import keep_big

    g["muzzle"] = mask_contours(keep_big(pale, 6000 * scale * scale), 8 * scale, 200 * scale, 6 * scale)
    if line_paths is None:
        line_paths = lineart(img)[0]["edges"]
    g["whiskers"] = stroke_whiskers(line_paths, seg, scale)
    if mark_source == "medial":
        g["markings"] = mark_strokes(seg, scale)
    else:
        near = cv2.dilate(seg["marks"].astype(np.uint8), disk(int(6 * scale))).astype(bool)
        H, W = near.shape
        inside = lambda p: near[np.clip(p[:, 1].astype(int), 0, H - 1), np.clip(p[:, 0].astype(int), 0, W - 1)].mean() > 0.6
        g["markings"] = [p for p in line_paths if inside(p)]
    return g, seg


def regions(img, scale=1.0, seg=None):
    seg = seg or segment(img, scale)
    s = lambda v: v * scale
    g = {
        "outline": mask_contours(seg["fg"], s(4), s(200), s(6)),
        "eyes": mask_contours(seg["eyes"], s(2), s(60), s(5)),
        "highlights": mask_contours(seg["highlights"], s(1), s(10), s(3)),
        "nose": mask_contours(seg["nose"], s(3), s(60), s(5)),
        "mouth": mask_contours(seg["mouth"], s(2), s(40), s(5)),
        "muzzle": mask_contours(seg["pale"], s(5), s(120), s(6)),
        "markings": mask_contours(seg["marks"], s(6), s(150), s(6)),
    }
    g["whiskers"] = whiskers(img, seg, scale)
    return g, seg
