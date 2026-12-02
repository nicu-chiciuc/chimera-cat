"""Raster to polylines: skeleton tracing for line maps, contour tracing for masks, and drawing."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import find_contours
from skimage.morphology import skeletonize

from common import resample, smooth

N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def skeleton_paths(binary, min_len=12):
    """Trace a binary line map's skeleton into pixel paths, split at junctions. Returns (n, 2) x,y arrays."""
    sk = skeletonize(binary > 0)
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    nb[~sk] = 0
    junction = sk & (nb >= 3)
    walk = sk & ~junction
    seen = np.zeros_like(sk)
    H, W = sk.shape
    paths = []

    def nexts(y, x):
        for dy, dx in N8:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and walk[yy, xx] and not seen[yy, xx]:
                yield yy, xx

    ys, xs = np.nonzero(walk)
    order = sorted(zip(ys, xs), key=lambda p: (nb[p] != 1, p))  # endpoints first
    for y, x in order:
        if seen[y, x]:
            continue
        path = [(y, x)]
        seen[y, x] = True
        for end in range(2):
            cy, cx = path[-1] if end == 0 else path[0]
            while True:
                nx = next(nexts(cy, cx), None)
                if nx is None:
                    break
                seen[nx] = True
                if end == 0:
                    path.append(nx)
                else:
                    path.insert(0, nx)
                cy, cx = nx
        if len(path) >= min_len:
            p = np.array(path, float)[:, ::-1]
            paths.append(p)
    return paths


def clean(paths, step=6.0, sigma=2.0, min_len=20.0):
    """Smooth and resample pixel paths; drop short ones (lengths in pixels)."""
    out = []
    for p in paths:
        closed = len(p) > 3 and np.linalg.norm(p[0] - p[-1]) < 1.5
        q = smooth(resample(p, 1.0), sigma * 2, closed)
        if np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1)) < min_len:
            continue
        q = resample(q, step)
        if len(q) >= 3:
            out.append(q)
    return out


def mask_contours(mask, sigma=2.0, min_len=30.0, step=6.0):
    """Sub-pixel boundary loops of a mask after blurring it (sigma px), closed and resampled."""
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma) if sigma > 0 else mask.astype(np.float32)
    m = np.pad(m, 1)
    out = []
    for c in find_contours(m, 0.5):
        p = c[:, ::-1] - 1
        if np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) < min_len:
            continue
        q = resample(p, step)
        if len(q) >= 3:
            if np.linalg.norm(q[0] - q[-1]) > 1e-6 and np.linalg.norm(p[0] - p[-1]) < 1e-6:
                q = np.vstack([q, q[:1]])
            out.append(q)
    return out


def draw(lines, size, base=None, color=(235, 235, 235), width=1, dim=0.0):
    """Draw (n, 2) polylines on black (or on a dimmed base image)."""
    h, w = size
    img = np.zeros((h, w, 3), np.uint8) if base is None else (base.astype(np.float32) * dim).astype(np.uint8)
    for p in lines:
        cv2.polylines(img, [np.round(p * 4).astype(np.int32)], False, color, width, cv2.LINE_AA, shift=2)
    return img


def label(img, text, scale=0.7):
    out = img.copy()
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, scale, (80, 220, 255), 2, cv2.LINE_AA)
    return out
