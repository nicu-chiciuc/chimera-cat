"""The canvas the shell is built on: front-reference px (x right, y down), sampled every STEP px,
holding the traced lines, the cat's silhouette (close-up, with the registered wide shot below and
the left cheek mirrored where the close-up crops the right), and Depth Anything V2's relief."""
import cv2
import numpy as np
from scipy import ndimage as ndi

from common import WORK, load_json, ref
from regions import segment

STEP = 4
X0, X1, Y0, Y1 = -420, 1380, -120, 2120


class Canvas:
    def __init__(self):
        d = load_json(WORK / "trace2d.json")
        self.meta = d["meta"]
        self.groups = {k: [np.array(p) for p in v] for k, v in d["groups"].items()}
        self.xs = np.arange(X0, X1, STEP)
        self.ys = np.arange(Y0, Y1, STEP)
        self.X, self.Y = np.meshgrid(self.xs, self.ys)
        s, t = self.meta["wide"]["scale"], np.array(self.meta["wide"]["shift"])
        self.s, self.t = s, t
        # the wide shot's px for every canvas cell, and whether a cell is inside the close-up
        self.wx, self.wy = (self.X - t[0]) / s, (self.Y - t[1]) / s
        self.in_front = (self.X >= 0) & (self.X < 960) & (self.Y >= 0) & (self.Y < 960)
        self.mid_x = self.meta["mid_x"]
        self.sil = self._silhouette()
        self.head = self.sil & (self.Y < self.chin_y())

    def sample(self, img, x, y, order=1):
        return ndi.map_coordinates(img.astype(np.float32), [y, x], order=order, mode="nearest")

    def _silhouette(self):
        fg_f = np.load(WORK / "fg_front.npy")
        wide_fg = segment(ref("wide"), 0.36)["fg"]
        S = self.sample(wide_fg, self.wx, self.wy) > 0.5
        F = self.sample(fg_f, self.X, self.Y) > 0.5
        Fm = self.sample(fg_f, 2 * self.mid_x - self.X, self.Y) > 0.5
        mirror_ok = ((2 * self.mid_x - self.X) >= 0) & ((2 * self.mid_x - self.X) < 960) & (self.Y >= 0) & (self.Y < 960) & ~self.in_front
        S = np.where(self.in_front, F, S) | (Fm & mirror_ok & (self.Y < 960))
        S = ndi.binary_fill_holes(cv2.morphologyEx(S.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool))
        lab, n = ndi.label(S)
        return lab == 1 + np.argmax(ndi.sum(S, lab, range(1, n + 1)))

    def chin_y(self):
        m = self.groups.get("muzzle", [])
        return max(p[:, 1].max() for p in m) if m else 1000.0

    def inflation(self):
        """round cross-sections from the distance to the silhouette's edge (px); only the scale the
        relief is fitted to"""
        d = ndi.distance_transform_edt(self.sil) * STEP
        # each part rounds with its own width: the head by the head's, the body by the body's
        R = np.where(self.Y < self.chin_y(), d[self.head].max(), d.max())
        R = cv2.GaussianBlur(R.astype(np.float32), (0, 0), 30)
        dd = np.minimum(d, R)
        return np.sqrt(np.maximum(0, dd * (2 * R - dd)))

    def disparity(self):
        df, dw = np.load(WORK / "dav2_front.npy"), np.load(WORK / "dav2_wide.npy")
        F = self.sample(df, self.X, self.Y)
        Wd = self.sample(dw, self.wx, self.wy)
        # map the wide shot's disparity onto the close-up's along the close-up's border, then feather across it
        inset = np.minimum(np.minimum(self.X, 959 - self.X), np.minimum(self.Y, 959 - self.Y))
        band = self.in_front & self.sil & (inset < 160) & (self.Y > 300)
        a, b = np.polyfit(Wd[band], F[band], 1)
        w = np.clip(inset / 120.0, 0, 1) * self.in_front
        D = w * F + (1 - w) * (a * Wd + b)
        rim = self.sil & ~ndi.binary_erosion(self.sil, iterations=3)
        return D - np.median(D[rim & self.head])

    def relief(self, infl):
        """Depth Anything's detail (disparity minus its 120 px blur), in px: the disparity's scale is
        set by a least-squares fit of disparity to the inflation over the head."""
        D = self.disparity()
        m = self.head & ndi.binary_erosion(self.sil, iterations=4)
        g = float(np.dot(D[m], infl[m]) / np.dot(D[m], D[m]))
        return g * (D - cv2.GaussianBlur(D.astype(np.float32), (0, 0), 120 / STEP))
