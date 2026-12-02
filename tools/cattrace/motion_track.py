"""Measure the kitten in every frame: `work/motion/raw.json`.

Every frame is first normalised by its nose: the front still's nose (frame 33) is found by
template matching over zoom and roll, and the frame is warped so the nose sits where it does in
frame 33 ("base px", 480 px). In that view the eyes and the mouth sit in fixed boxes:
- eyes: `h`, the dark shape's height across its middle; its corners (the ends) and the upper and
  lower edges along it;
- mouth: `area`, the dark area under the nose in rows wider than the philtrum's line, and `h`, the
  height of those rows.

Head pose, two ways (motion_common has the pose's terms):
- `marks`: landmarks alone, the nose and the four eye corners, fitted to the same points on the
  cat's shell;
- `outline`: held at the nose, the shell is turned until its crown, upper sides and ear flaps
  match the kitten's silhouette against the white background (the eye corners pull a little too).
  Each shot is fitted forwards and backwards, each frame starting from its neighbour, and the
  better fit is kept. In the turned stretch the nose looks smaller than the head is, so there
  the zoom is searched as well.

  python motion_track.py             every frame
  python motion_track.py 33 130 575  only these frames, printed
  python motion_track.py --outline   only the outline fit again, on work/motion/raw-frames.json
"""
import json
import struct
import sys
import time

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares, minimize

from common import REPO, save_json
from motion_common import BASE, CUTS, MOTION, N, REF_SCALE, Base, colour, gray, project, shot_of

NOSE_BOX = (400, 590, 520, 680)  # ref px: x0, x1, y0, y1
SCALES = np.geomspace(0.22, 1.5, 44)
ANGLES = np.arange(-36, 37, 3)
# boxes in base px (x0, x1, y0, y1): the eyes (viewer's left, right) and the mouth
EYE_BOX = [(63, 238, 160, 258), (258, 428, 140, 255)]
EYE_CY = (218, 200)
EYE_MIN_W = 45
MOUTH_BOX = (162, 332, 338, 470)
MOUTH_MIN_W = 24
BLACK = 20  # the pupil's grey level
OUTLINE_FROM = 0.0  # units: the outline fit uses the shell above this height (the eyes are at about 1)
TURNED = 0.93  # a nose match under this score: the head is turned away


def ink(box):
    """darkness 0..1 against the box's fur, glints closed over"""
    fur = np.percentile(box, 60)
    d = np.clip((fur - box.astype(np.float32)) / max(fur - BLACK, 30), 0, 1)
    return ndi.grey_closing(d, size=(7, 7)), fur


class Tracker:
    def __init__(self):
        self.b = b = Base()
        self.rg = cv2.cvtColor(b.ref, cv2.COLOR_BGR2GRAY)
        x0, x1, y0, y1 = NOSE_BOX
        self.tpl = cv2.resize(self.rg[y0:y1, x0:x1], None, fx=REF_SCALE, fy=REF_SCALE, interpolation=cv2.INTER_AREA)
        self.nose_ref = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        self.nose_base = self.nose_ref * REF_SCALE
        self.base = b.base_pose()
        self._outline_model()
        m0 = self.measure(gray(BASE))
        # landmarks: the nose's centre and the eye corners, as the same detector finds them in frame 33
        self.mp = np.array([self.nose_ref] + [np.array(c) / REF_SCALE for e in m0["eyes"] for c in (e["a"], e["b"])])
        self.mP = b.lift(self.mp)
        self.nP = self.mP[0]
        self.base_width = [e["width"] for e in m0["eyes"]]

    # -- the nose: zoom at no roll, then roll and zoom round the best
    def nose(self, g, prev=None):
        """prev: the last frame's match in the same shot; a far zoom must then win clearly"""
        def match(s, a):
            t = cv2.resize(self.tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if a:
                M = cv2.getRotationMatrix2D((t.shape[1] / 2, t.shape[0] / 2), a, 1.0)
                t = cv2.warpAffine(t, M, (t.shape[1], t.shape[0]), borderMode=cv2.BORDER_REFLECT)
            r = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            return float(mx), float(s), float(a), loc[0] + t.shape[1] / 2, loc[1] + t.shape[0] / 2

        best = max((match(s, 0) for s in SCALES), key=lambda r: r[0])
        if prev is not None:
            near = max((match(s, a) for s in prev[1] * np.geomspace(0.85, 1.18, 6) for a in prev[2] + np.arange(-9, 10, 3)), key=lambda r: r[0])
            if abs(np.log(best[1] / prev[1])) > 0.3 and best[0] < near[0] + 0.06:
                best = near
        best = max([match(s, a) for s in best[1] * np.geomspace(0.88, 1.12, 5) for a in ANGLES] + [best], key=lambda r: r[0])
        return max([match(best[1] * f, a) for f in np.geomspace(0.96, 1.04, 3) for a in best[2] + np.array([-1.5, 0, 1.5])], key=lambda r: r[0])

    def to_base(self, nose):
        """the similarity frame px -> base px that puts the found nose on frame 33's"""
        _, s, a, nx, ny = nose
        M = cv2.getRotationMatrix2D((nx, ny), -a, 1 / s)
        M[:, 2] += self.nose_base - np.array([nx, ny])
        return M

    def locked(self, q, nose):
        """the pose for (yaw, pitch, roll change, log zoom change) that keeps the nose where it was found"""
        yaw, pitch, droll, dk = q
        _, s, a, nx, ny = nose
        pose = np.array([yaw, pitch, a + droll, self.base[3] * s * np.exp(np.clip(dk, -0.7, 1.6)), 0.0, 0.0])
        uv, _ = project(self.nP[None], pose)
        pose[4:] = np.array([nx, ny]) - uv[0]
        return pose

    # -- eyes and mouth in base px
    def measure(self, g, nose=None):
        nose = nose or (1.0, 1.0, 0.0, *self.nose_base)
        M = self.to_base(nose)
        w = cv2.warpAffine(g, M, (480, 480), flags=cv2.INTER_LINEAR, borderValue=255)
        Mi = cv2.invertAffineTransform(M)
        back = lambda p: Mi[:, :2] @ np.asarray(p, float) + Mi[:, 2]
        eyes = []
        for e, (x0, x1, y0, y1) in enumerate(EYE_BOX):
            d, fur = ink(w[y0:y1, x0:x1])
            r = dict(fur=round(float(fur), 1), h=0.0, a=None, b=None, ab=None, top=None, bot=None, width=0.0, mask=None)
            m = cv2.morphologyEx((d > 0.45).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
            lab, n = ndi.label(m)
            cy = EYE_CY[e] - y0
            best, bw = None, 0
            # the eye: the widest dark shape whose middle is level with the eye's
            for k, sl in enumerate(ndi.find_objects(lab)):
                ys, xs = np.nonzero(lab[sl] == k + 1)
                wd = np.ptp(xs) + 1
                # an eye (or its lid line) is at least 45 px wide; the tear line under it is not
                if wd >= EYE_MIN_W and -32 < ys.mean() + sl[0].start - cy < 38 and wd > bw:
                    best, bw = k + 1, wd
            if best is not None:
                mm = lab == best
                ys, xs = np.nonzero(mm)
                xa, xb = xs.min(), xs.max()
                ya, yb = ys[xs <= xa + 3].mean(), ys[xs >= xb - 3].mean()
                # per column: the longest dark run, its top and bottom
                runs = []
                for c in range(xa, xb + 1):
                    col = np.nonzero(mm[:, c])[0]
                    p = max(np.split(col, np.nonzero(np.diff(col) > 1)[0] + 1), key=len)
                    runs.append((len(p), p[0], p[-1]))
                runs = np.array(runs, float)
                mid = slice(int(0.3 * len(runs)), max(int(0.3 * len(runs)) + 1, int(0.7 * len(runs))))
                q, t = np.linspace(0, 1, 9), np.linspace(0, 1, len(runs))
                r.update(h=round(float(np.median(runs[mid, 0])), 2), width=float(xb - xa),
                         a=back([xa + x0, ya + y0]).round(2).tolist(), b=back([xb + x0, yb + y0]).round(2).tolist(),
                         ab=[[float(xa + x0), round(float(ya + y0), 1)], [float(xb + x0), round(float(yb + y0), 1)]],
                         top=np.round(np.interp(q, t, runs[:, 1]) + y0, 1).tolist(), bot=np.round(np.interp(q, t, runs[:, 2]) + y0, 1).tolist())
                r["mask"] = (mm, x0, y0)
            eyes.append(r)
        x0, x1, y0, y1 = MOUTH_BOX
        d, fur = ink(w[y0:y1, x0:x1])
        m = d > 0.6
        # the opening: rows where the dark is wider than the philtrum's line
        rows = m.sum(1)
        wide = rows >= MOUTH_MIN_W
        yr = np.nonzero(wide)[0]
        mouth = dict(area=float(rows[wide].sum()), h=float(np.ptp(yr) + 1) if len(yr) else 0.0, fur=round(float(fur), 1),
                     top=float(yr.min() + y0) if len(yr) else None, bottom=float(yr.max() + y0) if len(yr) else None, mask=(m & wide[:, None], x0, y0))
        return dict(eyes=eyes, mouth=mouth)

    def corners(self, eyes):
        """the eye corners found, as (indices into the landmarks, frame px), if both eyes look sane"""
        idx, obs = [], []
        for e, c in enumerate(eyes):
            inside = c["a"] is not None and all(3 < v < 476 for p in (c["a"], c["b"]) for v in p)
            if inside and 0.6 < c["width"] / self.base_width[e] < 1.4:
                idx += [1 + 2 * e, 2 + 2 * e]
                obs += [c["a"], c["b"]]
        return (idx, np.array(obs)) if len(idx) == 4 else None

    # -- head pose from landmarks
    def marks_fit(self, nose_xy, eyes, pose0):
        c = self.corners(eyes)
        if c is None:
            return None
        P, obs = self.mP[[0] + c[0]], np.vstack([nose_xy, c[1]])

        def res(q):
            uv, _ = project(P, q)
            return (uv - obs).ravel() / (0.02 * pose0[3])

        r = least_squares(res, pose0, x_scale=np.array([5, 5, 5, pose0[3] * 0.05, 3, 3]))
        uv, _ = project(P, r.x)
        return r.x, float(np.sqrt(np.mean(np.sum((uv - obs) ** 2, 1)))) / r.x[3]

    # -- head pose from the outline: the shell's crown, sides and ear flaps against the silhouette
    def _outline_model(self):
        b = (REPO / "src" / "cat" / "cat-rings.bin").read_bytes()
        _, _, R, n, step, _, _ = struct.unpack_from("<4sHHIfHH", b, 0)
        y = np.frombuffer(b, "<i2", R, 20) * step
        cnt = np.frombuffer(b, "<u2", R, 20 + 2 * R)
        o = 20 + 4 * R
        x = np.frombuffer(b, "<i2", n, o) * step
        z = np.frombuffer(b, "<i2", n, o + 2 * n) * step
        P = np.column_stack([x, np.repeat(y, cnt), z])
        self.oP = P[P[:, 1] > OUTLINE_FROM]

    def silhouette(self, im):
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, chroma = lab[..., 0], np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
        fg = cv2.morphologyEx((~((L > 232) & (chroma < 14))).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, labm, st, _ = cv2.connectedComponentsWithStats(fg, 8)
        if n > 1:
            fg = labm == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        fg = ndi.binary_fill_holes(fg)
        H, W = fg.shape
        anyc, anyr = fg.any(0), fg.any(1)
        top = np.where(anyc, fg.argmax(0), H).astype(float)
        left = np.where(anyr, fg.argmax(1), W).astype(float)
        right = np.where(anyr, W - 1 - fg[:, ::-1].argmax(1), -1).astype(float)
        return dict(fg=fg, top=top, left=left, right=right, top_ok=anyc & (top > 2), left_ok=anyr & (left > 2), right_ok=anyr & (right < W - 3))

    def outline_res(self, pose, nose_y, sil, scale):
        uv, _ = project(self.oP, pose)
        uv = np.nan_to_num(uv, nan=-1e4)
        ncol, nrow = sil["top"].shape[0], sil["left"].shape[0]
        # the crown: per column, the highest point; points are a few px apart along a ring and the
        # rings 0.15 units apart, so the envelopes are closed over that gap
        gap = int(np.clip(0.2 * np.nan_to_num(pose[3]), 3, 25))
        xi = np.round(uv[:, 0]).astype(int)
        ok = (xi >= 0) & (xi < ncol)
        top = np.full(ncol, np.inf)
        np.minimum.at(top, xi[ok], uv[ok, 1])
        top = ndi.minimum_filter1d(top, gap)
        # fixed length: a column the model misses where the frame has head costs a constant
        head = sil["top_ok"] & (sil["top"] < nose_y)
        out = [np.where(np.isfinite(top) & sil["top_ok"], top - sil["top"], np.where(head, scale, 0.0))]
        # where the head runs off the frame's top, the model must reach the top too
        cut = ~sil["top_ok"] & (sil["top"] <= 2)
        out.append(np.where(cut, np.where(np.isfinite(top), np.maximum(0.0, top - 2), scale), 0.0))
        # the sides, from the crown down to the eyes
        yi = np.round(uv[:, 1]).astype(int)
        eye_y = project(np.array([[0.0, 1.0, 4.0]]), pose)[0][0, 1]
        ok = (yi >= 0) & (yi < nrow)
        lo, hi = np.full(nrow, np.inf), np.full(nrow, -np.inf)
        np.minimum.at(lo, yi[ok], uv[ok, 0])
        np.maximum.at(hi, yi[ok], uv[ok, 0])
        lo, hi = ndi.minimum_filter1d(lo, gap), ndi.maximum_filter1d(hi, gap)
        rows = np.isfinite(lo) & (np.arange(nrow) < eye_y)
        out.append(np.where(rows & sil["left_ok"], lo - sil["left"], 0.0))
        out.append(np.where(rows & sil["right_ok"], hi - sil["right"], 0.0))
        # and off its sides
        W = ncol - 1
        out.append(np.where(rows & ~sil["left_ok"] & (sil["left"] <= 2), np.maximum(0.0, lo - 2), 0.0))
        out.append(np.where(rows & ~sil["right_ok"] & (sil["right"] >= W - 2), np.maximum(0.0, W - 2 - hi), 0.0))
        return np.nan_to_num(np.concatenate(out) / scale, posinf=1.0, neginf=-1.0)

    def fit_outline(self, im, nose, corners=None, q0=None, turned=False, sil=None):
        """q = (yaw, pitch, roll change, log zoom change): a coarse grid of yaw and pitch, then a
        simplex refine with the outline's tolerance narrowing"""
        sil = sil or self.silhouette(im)

        def cost(q, tol, data_only=False):
            q = np.asarray(q, float)
            pose = self.locked(q, nose)
            sc = tol * pose[3]
            r = self.outline_res(pose, nose[4], sil, sc)
            c = float(np.mean(np.minimum(np.abs(r), 3)))
            if corners is not None:
                uv, _ = project(self.mP[corners[0]], pose)
                d = (uv - corners[1]) / sc
                c += 0.5 * float(np.mean(np.minimum(np.hypot(d[:, 0], 0.4 * d[:, 1]), 3)))
            if data_only:
                return c
            prior = (0.02 * q[0]) ** 2 + (0.02 * q[1]) ** 2 + (0.05 * q[2]) ** 2
            prior += 100 * max(0.0, 0.2 - q[3]) ** 2 if turned else (2 * q[3]) ** 2
            if q0 is not None:
                # the neighbour frame's pose: a head moves a few degrees a frame
                prior += np.sum(((q - q0) / np.array([6.0, 6.0, 4.0, 0.06])) ** 2)
            return c + 0.05 * prior

        dks = (0.4, 0.7, 1.0, 1.3) if turned else (0.0,)
        grid = sorted((cost([y, p, 0, d], 0.4), (y, p, d)) for y in range(-80, 81, 10) for p in range(-50, 61, 10) for d in dks)
        starts = [np.array([y, p, 0, d], float) for _, (y, p, d) in grid[:4 if turned else 2]]
        if q0 is not None:
            q0 = np.array(q0, float)
            starts.insert(0, q0.copy())
        best = None
        for x in starts:
            for tol in (0.3, 0.15):
                simplex = x + np.vstack([np.zeros(4), np.diag([4.0, 4.0, 2.0, 0.04])])
                x = minimize(cost, x, args=(tol,), method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=0.2, fatol=1e-3, maxfev=120)).x
            c = cost(x, 0.15)
            if best is None or c < best[1]:
                best = (x, c)
        return self.locked(best[0], nose), cost(best[0], 0.15, True), best[0]


def nose_tuple(row):
    n = row["nose"]
    return (n["score"], n["scale"], n["roll"], *n["xy"])


def per_frame(tr, frames, verbose=False):
    rows = []
    t0 = time.time()
    prev = None
    for i in frames:
        g = gray(i)
        nose = tr.nose(g, prev[1] if prev and prev[0] == shot_of(i) else None)
        prev = (shot_of(i), nose)
        m = tr.measure(g, nose)
        for part in m["eyes"] + [m["mouth"]]:
            part.pop("mask")
        _, s, a, nx, ny = nose
        mk = tr.marks_fit(np.array([nx, ny]), m["eyes"], tr.locked((0, 0, 0, 0), nose))
        row = dict(frame=i, shot=shot_of(i), nose=dict(score=round(nose[0], 3), scale=round(nose[1], 4), roll=round(nose[2], 2), xy=[round(nx, 1), round(ny, 1)]),
                   marks=None if mk is None else dict(pose=np.round(mk[0], 3).tolist(), err=round(mk[1], 4)), **m)
        rows.append(row)
        if verbose:
            print(i, row["nose"], "marks", row["marks"], "eyes", [(e["h"], e["width"]) for e in m["eyes"]], "mouth", m["mouth"]["area"], m["mouth"]["h"])
        elif i % 100 == 0:
            print(f"per-frame {i} {time.time() - t0:.0f}s", flush=True)
    return rows


def outline_pass(tr, rows):
    """each shot forwards then backwards, every frame starting from its neighbour; the better kept"""
    t0 = time.time()
    sils = {}
    bounds = CUTS + [N + 1]
    for s in range(len(CUTS)):
        seq = [r for r in rows if bounds[s] <= r["frame"] < bounds[s + 1]]
        for direction in (seq, seq[::-1]):
            q = None
            for r in direction:
                i = r["frame"]
                if i not in sils:
                    sils[i] = tr.silhouette(colour(i))
                turned = r["nose"]["score"] < TURNED
                c = None if turned else tr.corners(r["eyes"])
                pose, cost, q = tr.fit_outline(None, nose_tuple(r), c, q, turned, sils[i])
                old = r.get("outline")
                if old is None or cost < old["cost"]:
                    r["outline"] = dict(pose=np.round(pose, 3).tolist(), cost=round(cost, 4), q=np.round(q, 3).tolist(), turned=turned)
        sils.clear()
        print(f"outline shot {s} ({bounds[s]}-{bounds[s + 1] - 1}) {time.time() - t0:.0f}s", flush=True)


def main():
    tr = Tracker()
    if sys.argv[1:] == ["--outline"]:
        # the per-frame measures again from work/motion/raw-frames.json, only the outline fit rerun
        rows = json.loads((MOTION / "raw-frames.json").read_text())
        outline_pass(tr, rows)
        save_json(MOTION / "raw.json", rows)
        return
    args = [int(a) for a in sys.argv[1:]]
    if args:
        rows = per_frame(tr, args, verbose=True)
        for r in rows:
            turned = r["nose"]["score"] < TURNED
            pose, cost, _ = tr.fit_outline(colour(r["frame"]), nose_tuple(r), None if turned else tr.corners(r["eyes"]), None, turned)
            print(r["frame"], "outline", np.round(pose, 2), round(cost, 3))
        return
    rows = per_frame(tr, range(1, N + 1))
    save_json(MOTION / "raw-frames.json", rows)
    outline_pass(tr, rows)
    save_json(MOTION / "raw.json", rows)
    print(MOTION / "raw.json", len(rows))


if __name__ == "__main__":
    main()
