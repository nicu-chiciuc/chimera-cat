"""The cat's wireframe for the page (src/cat/cat-wire.json), drawn by the recipe of CHIMERA's 3D head
(src/ui/render/anatomy3d.ts buildRest): rings by height, verticals over the face and chest,
meridians round the back, the midline profile as the strong outline, and the features as their
own small groups (ear patches, eyeballs, the traced nose, mouth, whiskers and markings).

  python wire.py                                  src/cat/cat-wire.json
  python wire.py --step 0.47 --out work/w.json    another ring step (units), to compare
  python wire.py --uniform --out work/u.json      every point at the same tone and colour

The head's numbers, in cat units (0.6666 per cm, the throat's scale): rings 1.4 cm apart -> 0.93,
verticals at 1.2, 2.4 and 3.6 cm either side of the midline -> 0.8, 1.6, 2.4, meridians at 0.5 and
0.8 of the way round from the front -> the side and 0.3 pi behind it.

File: {"version": 1, "groups": [{"name", "lines": [{"p": [x, y, z, ...], "t": [tone 0..255, ...],
"c": "rrggbb..."}]}], "eyes": [{"c": [x, y, z], "r", "d": [x, y, z], "pupil"}]}. "t" and
"c" (one per point) are the still's brightness and colour at full brightness; groups without them
are drawn in their style's colour."""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

from common import OUT_JSON, resample, save_json, smooth
from export import surface_z, tone_of
from shell import P_BACK, Shell, lin_to_srgb, smoothstep

OUT = OUT_JSON.parent / "cat-wire.json"
STEP = 0.93
VERTICALS = (0.8, 1.6, 2.4)
MERIDIANS = (0.0, 0.3 * np.pi)
DS_FRONT, DS_BACK = 0.1, 0.2  # point spacing along a line, front and back (units)
BACK_DIM = 0.8
EAR_OUT = 0.25  # the ear patches stand this far out from the head
EAR_ROOT_IN = 0.3  # and grow from this far inside the crown's edge
EAR_FWD = 0.9  # the tip folds this far forward of the root
EYE_BALL, PUPIL = 1.12, 0.6  # the ball's radius over the eye's long half-axis; the pupil's over its short one
MARK_MIN = 0.6  # traced markings shorter than this (units) are left out


class Fur:
    """the still's linear colour at any point of the shell: the front from the stills, the back
    a plain fur colour per height, blending in from the silhouette's edge"""

    def __init__(self, sh):
        self.sh = sh
        ys = np.arange(sh.bottom, sh.top, 0.1)
        plain = []
        for y in ys:
            xl, xr = sh.extent(y)
            x = np.linspace(xl, xr, 41)[4:-4]
            plain.append(np.median(sh.colour(x, np.full_like(x, y)), 0))
        self.ys, self.plain = ys, ndi.gaussian_filter1d(np.array(plain), 3, axis=0, mode="nearest")

    def at(self, P):
        sh = self.sh
        out = np.zeros((len(P), 3))
        for i, (x, y, z) in enumerate(P):
            xl, xr = sh.extent(y)
            c, hw = 0.5 * (xl + xr), max(0.5 * (xr - xl), 1e-6)
            u = np.clip((x - c) / hw, -1, 1)
            if z >= 0:
                out[i] = sh.colour(np.array([np.clip(x, xl, xr)]), np.array([y]))[0]
                continue
            edge = sh.colour(np.array([xl + 0.05 if u < 0 else xr - 0.05]), np.array([y]))[0]
            plain = np.array([np.interp(y, self.ys, self.plain[:, k]) for k in range(3)])
            s = 1 - smoothstep(0.55, 1.0, abs(u))
            out[i] = (1 - s) * edge + s * plain
        return out

    def line(self, P, uniform):
        lin = self.at(P)
        t = tone_of(lin)
        back = P[:, 2] < 0
        t[back] *= BACK_DIM
        if uniform:
            t[:] = 0.65
            lin[:] = np.median(self.plain, 0)
        rgb = lin_to_srgb(lin / np.maximum(1e-4, lin.max(1, keepdims=True)))
        return dict(p=P, t=t, rgb=rgb)


def runs(P, ok):
    """split a polyline into the runs where ok holds"""
    out, cur = [], []
    for p, k in zip(P, ok):
        if k:
            cur.append(p)
        elif cur:
            out.append(np.array(cur))
            cur = []
    if cur:
        out.append(np.array(cur))
    return [r for r in out if len(r) >= 3]


def even(P, ds):
    return resample(P, ds) if len(P) > 1 else P


def rings(sh, step):
    out = []
    y = sh.top - 0.25 * step
    while y > sh.bottom:
        P, _, _ = sh.ring(y, DS_FRONT, DS_BACK)
        out.append(np.vstack([P, P[:1]]))
        y -= step
    return out


def back_z(sh, x, y):
    xl, xr = sh.extent(y)
    c, hw = 0.5 * (xl + xr), max(0.5 * (xr - xl), 1e-6)
    _, B, _ = sh.depths(y)
    u = np.clip((x - c) / hw, -1, 1)
    return -B * (1 - abs(u) ** P_BACK) ** (1 / P_BACK)


def verticals(sh):
    ys = np.arange(sh.top, sh.bottom, -0.05)
    out = []
    for x0 in VERTICALS:
        for x in (-x0, x0):
            P, ok = [], []
            for y in ys:
                xl, xr = sh.extent(y)
                c, hw = 0.5 * (xl + xr), 0.5 * (xr - xl)
                inside = abs(x - c) < 0.97 * hw
                P.append([x, y, sh.front_z(np.array([x]), y)[0] if inside else 0])
                ok.append(inside)
            out += [even(r, DS_FRONT) for r in runs(np.array(P), ok)]
    return out


def meridians(sh):
    ys = np.arange(sh.top, sh.bottom, -0.05)
    out = []
    for th in MERIDIANS:
        for side in (-1, 1):
            P = []
            for y in ys:
                xl, xr = sh.extent(y)
                c, hw = 0.5 * (xl + xr), 0.5 * (xr - xl)
                _, B, _ = sh.depths(y)
                P.append([c + side * hw * np.cos(th) ** (2 / P_BACK), y, -B * np.sin(th) ** (2 / P_BACK)])
            out.append(even(np.array(P), DS_BACK))
    return out


def profile(sh):
    """the midline (x = 0) outline: up the front, over the crown, down the back"""
    ys = np.arange(sh.bottom, sh.top, 0.04)
    ys = ys[[abs(sh.extent(y)[0]) > 0.05 and abs(sh.extent(y)[1]) > 0.05 for y in ys]]
    front = np.array([[0, y, sh.front_z(np.array([0.0]), y)[0]] for y in ys])
    back = np.array([[0, y, back_z(sh, 0.0, y)] for y in ys[::-1]])
    return even(smooth(np.vstack([front, back]), 2), 0.08)


def ears(sh):
    """each folded ear as a small wire patch: a flap from its root on the crown out to the traced
    tip, its top edge doubled where it folds over, two lines across it, standing off the head"""
    out = []
    for side in (-1, 1):
        strokes = [sh.ux(p[:, 0]) for p in sh.cv.groups["ears"]]
        traced = [p for p, x in zip(sh.cv.groups["ears"], strokes) if np.sign(x.mean()) == side]
        p = max(traced, key=len)
        X, Y = sh.ux(p[:, 0]), sh.uy(p[:, 1])
        tip = np.array([X[np.argmax(side * X)], Y[np.argmax(side * X)]])
        top = np.array([X[np.argmin(side * X)], Y[np.argmin(side * X)]])
        crown = lambda y: sh.extent(y)[1 if side > 0 else 0] - side * EAR_ROOT_IN
        r1 = np.array([crown(top[1] + 0.1), top[1] + 0.1])
        r2 = np.array([crown(tip[1] - 0.55), tip[1] - 0.55])
        # the root on the crown, the rest standing out from the head's middle, most at the tip
        reach = lambda x: np.clip(side * (x - r1[0]) / (side * (tip[0] - r1[0])), 0, 1)
        # and folded forward: the tip comes towards the viewer, so from the side the flap is a curl
        lift = lambda P: np.array([[x + side * EAR_OUT * reach(x), y + 0.5 * EAR_OUT * reach(x), sh.ear_z(x, y) + 0.2 + EAR_FWD * reach(x) ** 1.5] for x, y in P])
        edge = lambda a, b, bow: np.array([a + (b - a) * t + bow * np.sin(np.pi * t) * np.array([-(b - a)[1], (b - a)[0]]) for t in np.linspace(0, 1, 14)])
        upper, lower, root = edge(r1, tip, 0.12 * side), edge(tip, r2, 0.08 * side), edge(r2, r1, 0.0)
        out.append(lift(np.vstack([upper, lower[1:], root[1:]])))
        # the fold: the top edge again, a little in and raised, as the flap turns over
        fold = lift(upper + 0.12 * ((r1 + r2 + tip) / 3 - upper))
        fold[:, 2] += 0.12
        out.append(fold)
        for f in (0.35, 0.68):
            a, b = r1 + (tip - r1) * f, r2 + (tip - r2) * f
            out.append(lift(edge(a, b, 0.0)))
    return out


def lids(sh, eyes_):
    """each eye's opening: an ellipse fitted to the traced eye, laid on the eyeball's front"""
    out = []
    for p, e in zip(sh.cv.groups["eyes"], eyes_):
        P = np.column_stack([sh.ux(p[:, 0]), sh.uy(p[:, 1])]).astype(np.float32)
        (cx, cy), (w, h), ang = cv2.fitEllipse(P)
        t = np.linspace(0, 2 * np.pi, 49)
        a, b, th = w / 2, h / 2, np.radians(ang)
        x = cx + a * np.cos(t) * np.cos(th) - b * np.sin(t) * np.sin(th)
        y = cy + a * np.cos(t) * np.sin(th) + b * np.sin(t) * np.cos(th)
        c, r = np.array(e["c"]), e["r"] * 1.03
        z = c[2] + np.sqrt(np.maximum(0, r * r - (x - c[0]) ** 2 - (y - c[1]) ** 2))
        out.append(np.column_stack([x, y, z]))
    return out


def on_face(sh, P):
    """2D points (units) onto the shell's front, a little in front of it"""
    return np.column_stack([P, [surface_z(sh, a, b, False) + 0.04 for a, b in P]])


def units(sh, p):
    return np.column_stack([sh.ux(p[:, 0]), sh.uy(p[:, 1])])


def traced(sh, name, sigma, min_len):
    """round 1's traced curves, smoothed (sigma in 0.02-unit steps), on the shell's front"""
    lines = []
    for p in sh.cv.groups.get(name, []):
        P = units(sh, p)
        if np.linalg.norm(np.diff(P, axis=0), axis=1).sum() < min_len:
            continue
        lines.append(on_face(sh, resample(smooth(resample(P, 0.02), sigma), 0.08)))
    return lines


def muzzle(sh):
    """the white muzzle's edge: only its right lobe traces cleanly, so it goes both sides, mirrored
    about the nose's middle"""
    p = units(sh, max(sh.cv.groups["muzzle"], key=len))
    mid = units(sh, sh.cv.groups["nose"][0])[:, 0].mean()
    q = resample(smooth(resample(p, 0.02), 15), 0.08)
    return [on_face(sh, q), on_face(sh, np.column_stack([2 * mid - q[:, 0], q[:, 1]]))]


def closed(P, sigma):
    q = smooth(resample(np.vstack([P, P[:1]]), 0.02), sigma, closed=True)
    q = resample(q, 0.06)
    q[-1] = q[0]
    return q


def nose_mouth(sh):
    """the nose leather, smoothed; the mouth's opening below the traced mouth's waist, and the
    philtrum from the nose down to it"""
    nose = closed(units(sh, sh.cv.groups["nose"][0]), 6)
    m = units(sh, sh.cv.groups["mouth"][0])
    # the waist: the narrowest row between the nose and the opening
    ys = np.linspace(m[:, 1].min() + 0.15, m[:, 1].max() - 0.15, 40)
    width = [np.ptp(m[np.abs(m[:, 1] - y) < 0.03, 0]) if (np.abs(m[:, 1] - y) < 0.03).sum() > 1 else 9 for y in ys]
    waist = ys[int(np.argmin(width))]
    opening = closed(m[m[:, 1] < waist - 0.05], 4)
    top = opening[np.argmax(opening[:, 1])]
    bottom = nose[np.argmin(nose[:, 1])]
    philtrum = np.linspace(bottom, top, 8)
    return [on_face(sh, nose)], [on_face(sh, opening), on_face(sh, philtrum)]


def eyes(sh):
    """an eyeball per traced eye: centred behind the opening, its front at the surface"""
    out = []
    for p in sh.cv.groups["eyes"]:
        P = np.column_stack([sh.ux(p[:, 0]), sh.uy(p[:, 1])]).astype(np.float32)
        (cx, cy), (w, h), _ = cv2.fitEllipse(P)
        big, small = max(w, h) / 2, min(w, h) / 2
        r = EYE_BALL * big
        front = surface_z(sh, cx, cy, False)
        # looking straight ahead and a little outwards, as a cat's eyes are set
        d = np.array([0.12 * np.sign(cx), 0.0, 1.0])
        d /= np.linalg.norm(d)
        c = np.array([cx, cy, front]) - d * r * 0.9
        out.append(dict(c=np.round(c, 3).tolist(), r=round(float(r), 3), d=np.round(d, 3).tolist(), pupil=round(float(PUPIL * small), 3)))
    return out


def pack(lines, fur=None, uniform=False):
    out = []
    for P in lines:
        P = np.asarray(P, float)
        e = {"p": np.round(P, 2).ravel().tolist()}
        if fur is not None:
            d = fur.line(P, uniform)
            e["t"] = np.round(255 * d["t"]).astype(int).tolist()
            e["c"] = "".join("%02x%02x%02x" % tuple(v) for v in np.round(255 * d["rgb"]).astype(int))
        out.append(e)
    return out


def main():
    args = sys.argv[1:]
    opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
    step, out, uniform = opt("--step", STEP), opt("--out", str(OUT)), "--uniform" in args
    sh = Shell()
    fur = Fur(sh)
    shell = {"rings": rings(sh, step), "verticals": verticals(sh), "meridians": meridians(sh)}
    groups = [{"name": k, "lines": pack(v, fur, uniform)} for k, v in shell.items()]
    groups.append({"name": "profile", "lines": pack([profile(sh)])})
    groups.append({"name": "earwire", "lines": pack(ears(sh))})
    groups.append({"name": "markings", "lines": pack(traced(sh, "markings", 10, MARK_MIN))})
    groups.append({"name": "muzzle", "lines": pack(muzzle(sh))})
    nose, mouth = nose_mouth(sh)
    groups += [{"name": "nose", "lines": pack(nose)}, {"name": "mouth", "lines": pack(mouth)}]
    eyes_ = eyes(sh)
    groups.append({"name": "lids", "lines": pack(lids(sh, eyes_))})
    doc = {"version": 1, "units": "head width = 10", "step": step, "groups": groups, "eyes": eyes_}
    save_json(out, doc)
    print(out, Path(out).stat().st_size, "bytes", {g["name"]: (len(g["lines"]), sum(len(l["p"]) // 3 for l in g["lines"])) for g in groups})


if __name__ == "__main__":
    main()
