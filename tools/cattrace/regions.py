"""Segment a reference still into the cat's regions by colour and local lightness.

Masks: fg (the cat), eyes, highlights, nose, mouth, pale (muzzle, eye rings, forehead stripes),
dark (fur markings). Thresholds are on CIELAB (OpenCV 0-255 scale) after an edge-keeping blur;
`rel` is lightness minus its 45 px blur, so shading across the face does not read as a marking.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def keep_big(mask, min_area):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    areas = ndi.sum(mask, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.nonzero(areas >= min_area)[0])


def largest(mask):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    return lab == 1 + np.argmax(ndi.sum(mask, lab, range(1, n + 1)))


def channels(img):
    s = cv2.bilateralFilter(img, 9, 40, 7)
    lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    rel = L - cv2.GaussianBlur(L, (0, 0), 45)
    return L, a, b, rel


def segment(img, scale=1.0):
    """scale: pixels per pixel of the 960 px front reference (areas and radii follow it)."""
    L, a, b, rel = channels(img)
    r = lambda v: max(1, int(round(v * scale)))
    A = lambda v: v * scale * scale
    chroma = np.hypot(a - 128, b - 128)
    bg = (L > 236) & (chroma < 12)
    fg = ~bg
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, disk(r(4))).astype(bool)
    fg = ndi.binary_fill_holes(largest(fg))
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, disk(r(6))).astype(bool)

    H, W = L.shape
    yy, xx = np.mgrid[0:H, 0:W]
    inner = cv2.erode(fg.astype(np.uint8), disk(r(10))).astype(bool)

    # eyes: the darkest round blobs, not reddish (the nose is)
    dark = (L < 60) & (a < 139) & inner
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, disk(r(3))).astype(bool)
    lab_, n = ndi.label(dark)
    blobs = []
    for i in range(1, n + 1):
        m = lab_ == i
        area = m.sum()
        if area < A(1500):
            continue
        ys, xs = np.nonzero(m)
        h, w = np.ptp(ys) + 1, np.ptp(xs) + 1
        blobs.append((area, min(h, w) / max(h, w), ys.mean(), xs.mean(), m))
    # two biggest roundish blobs whose centres are level with each other
    cands = sorted([bl for bl in blobs if bl[1] > 0.5], key=lambda t: -t[0])[:4]
    eyes = np.zeros_like(fg)
    best = None
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            if abs(cands[i][2] - cands[j][2]) < 120 * scale and abs(cands[i][3] - cands[j][3]) > 200 * scale:
                s = cands[i][0] + cands[j][0]
                if best is None or s > best[0]:
                    best = (s, cands[i], cands[j])
    eye_list = []
    if best:
        for c in best[1:]:
            m = ndi.binary_fill_holes(cv2.morphologyEx(c[4].astype(np.uint8), cv2.MORPH_CLOSE, disk(r(8))).astype(bool))
            eyes |= m
            eye_list.append(m)
    eye_y = np.mean([c[2] for c in best[1:]]) if best else 0.4 * H
    eye_x = sorted([c[3] for c in best[1:]]) if best else [0.3 * W, 0.7 * W]
    mid_x = 0.5 * (eye_x[0] + eye_x[1])
    eye_gap = eye_x[1] - eye_x[0]

    highlights = eyes & (L > 150)
    highlights = keep_big(highlights, A(20))

    # nose: dark and reddish, below the eyes, on the midline
    # (the bridge above it is ginger-brown, L 75-120; the leather is L < 62)
    nose = (L < 62) & (a > 136) & inner & (yy > eye_y + 0.3 * eye_gap) & (np.abs(xx - mid_x) < 0.3 * eye_gap) & (yy < eye_y + 0.9 * eye_gap)
    nose = cv2.morphologyEx(nose.astype(np.uint8), cv2.MORPH_OPEN, disk(r(4))).astype(bool)
    nose = largest(keep_big(nose, A(800)))
    nose = ndi.binary_fill_holes(cv2.morphologyEx(nose.astype(np.uint8), cv2.MORPH_CLOSE, disk(r(6))).astype(bool))
    nose_bottom = np.nonzero(nose.any(1))[0].max() if nose.any() else eye_y + 0.6 * eye_gap

    # mouth: near-black below the nose, between the eyes' columns
    mouth = (L < 70) & (rel < -25) & inner & (yy > nose_bottom - r(10)) & (np.abs(xx - mid_x) < 0.6 * eye_gap) & (yy < nose_bottom + 0.6 * eye_gap)
    mouth = keep_big(cv2.morphologyEx(mouth.astype(np.uint8), cv2.MORPH_OPEN, disk(r(2))).astype(bool), A(300)) & ~nose

    face = eyes | nose | mouth
    pale = (rel > 16) & (L > 170) & inner & ~cv2.dilate(face.astype(np.uint8), disk(r(4))).astype(bool)
    pale = cv2.morphologyEx(pale.astype(np.uint8), cv2.MORPH_OPEN, disk(r(5))).astype(bool)
    pale = keep_big(pale, A(900)) & ~highlights

    marks = (rel < -18) & (L > 50) & inner & ~cv2.dilate(face.astype(np.uint8), disk(r(10))).astype(bool)
    marks = cv2.morphologyEx(marks.astype(np.uint8), cv2.MORPH_OPEN, disk(r(5))).astype(bool)
    marks = keep_big(marks, A(2500))

    # muzzle and eye rings: white fur has little chroma whatever its shading (ginger is 28-35)
    ch = np.hypot(cv2.GaussianBlur(a, (0, 0), 3 * scale) - 128, cv2.GaussianBlur(b, (0, 0), 3 * scale) - 128)
    white = (ch < 18) & (L > 120) & inner & ~cv2.dilate(face.astype(np.uint8), disk(r(3))).astype(bool)
    white = keep_big(cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, disk(r(4))).astype(bool), A(1500))
    lab_, n = ndi.label(white)
    muzzle = np.zeros_like(white)
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab_ == i)
        if ys.mean() > nose_bottom - 0.25 * eye_gap and abs(xs.mean() - mid_x) < 0.9 * eye_gap:
            muzzle |= lab_ == i

    # ears: the most saturated orange, above the eyes, off the midline
    ears = fg & (ch > 42) & (yy < eye_y - 0.1 * eye_gap) & (np.abs(xx - mid_x) > 0.6 * eye_gap)
    ears = keep_big(cv2.morphologyEx(ears.astype(np.uint8), cv2.MORPH_OPEN, disk(r(3))).astype(bool), A(600))

    return dict(fg=fg, eyes=eyes, highlights=highlights, nose=nose, mouth=mouth, pale=pale, marks=marks, muzzle=muzzle, ears=ears, chroma=ch,
                eye_list=eye_list, eye_y=eye_y, eye_x=eye_x, mid_x=mid_x, nose_bottom=nose_bottom, L=L, rel=rel)
