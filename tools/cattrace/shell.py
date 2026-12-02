"""The cat's closed surface, in units (head width 10, x right, y up, z towards the viewer, origin
mid-head). Every horizontal slice is one closed ring: the front half follows the traced silhouette
with a flattened (superelliptic) face plus Depth Anything's relief and a muzzle bump; the back half
is a rounder curve whose depth comes from a side profile (dome, nape, body). Tone and colour for a
point come from the registered stills (close-up for the head, wide shot elsewhere)."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator

from common import ref
from lift import Canvas
from regions import segment

# side profile (y, front depth F, back depth B), units; the body below follows the width (BODY_F, BODY_B)
PROFILE = [(1.0, 4.3, 5.6), (-0.5, 4.3, 5.4), (-2.6, 4.0, 4.7), (-4.2, 3.7, 4.5), (-5.6, 3.8, 4.6), (-7.5, 4.3, 5.4)]
BODY_F, BODY_B = 0.62, 0.9  # times the row's half-width: a sitting body deeper than wide behind the chest
BODY_FROM, BODY_BLEND = -7.5, 2.5
P_FACE, P_BODY, P_BACK = 2.8, 2.3, 2.1  # superellipse exponents of the front (head, body) and the back
DOME_FROM = 0.0  # above this height the head's width follows an ellipse up to the crown, cutting off the ear corners
NECK_SMOOTH = 0.8  # units: how far the silhouette's edges are blurred over the neck
EAR_FROM = 1.0 # beyond the crown above this height is ear; below it, cheek fur the shell leaves out
EAR_ROOT, EAR_THICK = 0.6, 0.35  # how far into the crown an ear flap starts, and its thickness (units)
RELIEF = 0.5# Depth Anything's relief (muzzle, nose, eye sockets), times its fitted scale


def srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def extended(img, fg, core_px):
    """Linear RGB of a still with the fur's own colour pushed outward past a slightly eroded matte,
    so samples at the silhouette never pick up the white background."""
    lin = srgb_to_lin(img[..., ::-1].astype(np.float32) / 255)
    core = cv2.erode(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * core_px + 1,) * 2)).astype(bool)
    _, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
    ext = lin[iy, ix]
    soft = cv2.GaussianBlur(ext, (0, 0), 2 * core_px)
    return np.where(core[..., None], lin, soft)


class Shell:
    def __init__(self):
        cv = self.cv = Canvas()
        self.mid = cv.mid_x
        chin = cv.chin_y()
        col = int(round((cv.mid_x - cv.xs[0]) / (cv.xs[1] - cv.xs[0])))
        top = cv.ys[np.nonzero(cv.sil[:, col])[0].min()]
        rows = (cv.ys > cv.meta["eye_y"]) & (cv.ys < chin)
        width = max(np.ptp(cv.xs[np.nonzero(cv.sil[i])[0]]) for i in np.nonzero(rows)[0])
        self.S = width / 10.0
        self.cy = 0.5 * (top + chin)
        self.chin = self.uy(chin)

        # per canvas row: the longest run of the silhouette; the close-up crops the right cheek, so
        # there the head's edge is the left one mirrored about the face's midline
        yu, xl, xr = [], [], []
        for i, y in enumerate(cv.ys):
            run = np.nonzero(cv.sil[i])[0]
            if len(run) < 3:
                continue
            c = max(np.split(run, np.nonzero(np.diff(run) > 1)[0] + 1), key=len)
            l, r = cv.xs[c[0]], cv.xs[c[-1]]
            if y < 960 and r >= 948:
                r = max(r, 2 * self.mid - l)
            yu.append(self.uy(y))
            xl.append(self.ux(l))
            xr.append(self.ux(r))
        yu, xl, xr = np.array(yu[::-1]), np.array(xl[::-1]), np.array(xr[::-1])
        # the head's edge (close-up) meets the body's (wide shot) in a step at the shoulders; a step is
        # a shelf no horizontal slice crosses, so the neck's edges are smoothed far more than the rest
        neck = smoothstep(-2.5, -4.0, yu) * (1 - smoothstep(-6.0, -8.0, yu))
        soft = lambda v, s: ndi.gaussian_filter1d(v, s, mode="nearest")
        row = (cv.ys[1] - cv.ys[0]) / self.S
        xl, xr = [(1 - neck) * soft(v, 1.5) + neck * soft(v, NECK_SMOOTH / row) for v in (xl, xr)]
        self.top, self.bottom = yu.max(), yu.min()
        # the crown: an ellipse from the head's half-width at DOME_FROM up to the top
        hw0 = 0.5 * (np.interp(DOME_FROM, yu, xr) - np.interp(DOME_FROM, yu, xl))
        t = np.clip((yu - DOME_FROM) / (self.top - DOME_FROM), 0, 1)
        dome = np.where(yu > DOME_FROM, hw0 * np.sqrt(np.maximum(0, 1 - t * t)), np.inf)
        self.ry, self.rxl, self.rxr = yu, np.maximum(xl, -dome), np.minimum(xr, dome)
        self.sxl, self.sxr = xl, xr  # the silhouette's own edges: beyond the crown, the folded ears
        self.hw_head = hw0

        prof = np.array(PROFILE)[::-1]
        self.pf, self.pb = PchipInterpolator(prof[:, 0], prof[:, 1]), PchipInterpolator(prof[:, 0], prof[:, 2])

        # relief on the canvas grid, in units: Depth Anything's detail, faded out over the crown
        # (where its high-pass only sees the head's edge)
        rel = RELIEF * cv.relief(cv.inflation()) / self.S
        rel *= smoothstep(self.top, self.top - 3.0, self.uy(cv.Y))
        rel = np.where(cv.sil, rel, 0)
        self.relief_map = cv2.GaussianBlur(rel.astype(np.float32), (0, 0), 1.5)

        # stills: linear colour with the fur extended past the matte; the wide shot matched to the close-up
        front, wide = ref("front"), ref("wide")
        self.front_lin = extended(front, segment(front, 1.0)["fg"], 6)
        self.wide_lin = extended(wide, segment(wide, 0.36)["fg"], 3)
        self.wide_s, self.wide_t = cv.s, cv.t
        inner = cv2.erode(cv.sil.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & cv.in_front & (cv.Y < 900)
        f = self.sample_still(self.front_lin, cv.X[inner], cv.Y[inner])
        w = self.sample_still(self.wide_lin, (cv.X[inner] - cv.t[0]) / cv.s, (cv.Y[inner] - cv.t[1]) / cv.s)
        self.wide_gain = np.median(f, 0) / np.maximum(1e-4, np.median(w, 0))

    def ux(self, X):
        return (X - self.mid) / self.S

    def uy(self, Y):
        return -(Y - self.cy) / self.S

    def px(self, x, y):
        return self.mid + x * self.S, self.cy - y * self.S

    @staticmethod
    def sample_still(img, x, y):
        return np.stack([ndi.map_coordinates(img[..., k], [y, x], order=1, mode="nearest") for k in range(3)], -1)

    def extent(self, y):
        return np.interp(y, self.ry, self.rxl), np.interp(y, self.ry, self.rxr)

    def depths(self, y):
        """front depth F, back depth B and the front's exponent at height y"""
        xl, xr = self.extent(y)
        hw = 0.5 * (xr - xl)
        yc = np.clip(y, PROFILE[-1][0], PROFILE[0][0])
        crown = np.clip(hw / self.hw_head, 0, 1) if y > DOME_FROM else 1.0
        F, B = float(self.pf(yc)) * crown, float(self.pb(yc)) * crown
        b = smoothstep(BODY_FROM, BODY_FROM - BODY_BLEND, y)
        F, B = (1 - b) * F + b * BODY_F * hw, (1 - b) * B + b * BODY_B * hw
        p = P_FACE + (P_BODY - P_FACE) * smoothstep(-3.5, -7.0, y)
        return F, B, p

    def relief(self, x, y):
        X, Y = self.px(x, y)
        q = [(np.asarray(Y) - self.cv.ys[0]) / (self.cv.ys[1] - self.cv.ys[0]), (np.asarray(X) - self.cv.xs[0]) / (self.cv.xs[1] - self.cv.xs[0])]
        return ndi.map_coordinates(self.relief_map, q, order=1, mode="nearest")

    def front_z(self, x, y):
        """the front surface at (x, y); nan outside the slice"""
        xl, xr = self.extent(y)
        c, hw = 0.5 * (xl + xr), 0.5 * (xr - xl)
        F, _, p = self.depths(y)
        u = np.clip((np.asarray(x, float) - c) / max(hw, 1e-6), -1, 1)
        g = (1 - np.abs(u) ** p) ** (1 / p)
        return F * g + self.relief(x, np.full_like(u, y)) * g ** 2

    def ear_span(self, y, side):
        """where the folded ear on `side` (-1 left, 1 right) leaves the crown and where it ends, or None"""
        if y < EAR_FROM:
            return None
        xl, xr = self.extent(y)
        inner, outer = (xl, np.interp(y, self.ry, self.sxl)) if side < 0 else (xr, np.interp(y, self.ry, self.sxr))
        return (inner, outer) if abs(outer - inner) > 0.2 else None

    def ear_z(self, x, y):
        """the ear flaps' middle: from the crown's front near its edge, drooping back towards the tip"""
        side = 1 if x > 0 else -1
        xl, xr = self.extent(y)
        inner = xr if side > 0 else xl
        z_in = 0.75 * self.front_z(np.array([inner - side * EAR_ROOT]), y)[0]
        span = self.ear_span(y, side)
        s = np.clip((x - inner) * side / abs(span[1] - span[0]), 0, 1) if span else 0.0
        return z_in * (1 - 0.45 * s)

    def ear_ring(self, y, side, ds):
        """a thin closed slice through one ear flap, from inside the crown out to the ear's edge and back"""
        span = self.ear_span(y, side)
        if span is None:
            return None
        inner, outer = span[0] - side * EAR_ROOT, span[1]
        n = max(4, int(abs(outer - inner) / ds) + 1)
        x = np.linspace(inner, outer, n)
        mid = np.array([self.ear_z(xi, y) for xi in x])
        s = np.sin(np.pi * np.linspace(0, 1, n)) ** 0.5
        front = np.column_stack([x, np.full(n, y), mid + EAR_THICK * 0.35 * s])
        back = np.column_stack([x, np.full(n, y), mid - EAR_THICK * 0.65 * s])[::-1][1:-1]
        return np.vstack([front, back]), np.concatenate([np.ones(n, bool), np.zeros(len(back), bool)])

    def ring(self, y, ds_front, ds_back, dense=2400):
        """one closed slice at height y, resampled: front from left to right, then the back.
        Returns points (n, 3), u in [-1, 1] across the row, and whether each point is on the front."""
        xl, xr = self.extent(y)
        c, hw = 0.5 * (xl + xr), 0.5 * (xr - xl)
        F, B, p = self.depths(y)
        phi = np.linspace(0, 2 * np.pi, dense, endpoint=False)
        u = -np.cos(phi)
        front = phi <= np.pi
        x = c + hw * u
        gf = (1 - np.abs(u) ** p) ** (1 / p)
        gb = (1 - np.abs(u) ** P_BACK) ** (1 / P_BACK)
        z = np.where(front, F * gf + self.relief(x, np.full_like(x, y)) * gf ** 2, -B * gb)
        P = np.column_stack([x, np.full_like(x, y), z])
        # resample with a spacing that is fine on the front and coarse behind
        h = ds_front + (ds_back - ds_front) * np.where(front, 0, 1 - smoothstep(0.7, 1.0, np.abs(u)))
        seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
        dens = np.concatenate([[0], np.cumsum(seg / h)])
        n = max(8, int(round(dens[-1])))
        t = np.linspace(0, dens[-1], n, endpoint=False)
        Pc = np.vstack([P, P[:1]])
        out = np.column_stack([np.interp(t, dens, Pc[:, k]) for k in range(3)])
        uu = np.interp(t, dens, np.append(u, u[0]))
        ff = np.interp(t, dens, np.append(front, front[0]).astype(float)) > 0.5
        return out, uu, ff

    def colour(self, x, y):
        """linear RGB seen at front points (x, y): the close-up where it covers, the wide shot elsewhere, feathered"""
        X, Y = self.px(x, y)
        inset = np.minimum(np.minimum(X, 959 - X), np.minimum(Y, 959 - Y))
        wc = np.clip(inset / 60.0, 0, 1)
        f = self.sample_still(self.front_lin, np.clip(X, 0, 959), np.clip(Y, 0, 959))
        w = self.sample_still(self.wide_lin, (X - self.wide_t[0]) / self.wide_s, (Y - self.wide_t[1]) / self.wide_s) * self.wide_gain
        return wc[:, None] * f + (1 - wc[:, None]) * w
