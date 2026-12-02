"""Write the traced lines lifted onto the shell (src/cat/cat-lines.json) and the shell's dense
slices (src/cat/cat-rings.bin). The page draws the whiskers and glints from cat-lines.json and its
wireframe from wire.py's cat-wire.json; tools/cattrace/throat.ts fits the throat to the mouth and
nose lines and to the slices, so both files stay as they are (round 2's tone rings, no longer drawn).

cat-rings.bin, little-endian: "CATR", u16 version 1, u16 rings R, u32 points N, f32 step (units per
count), u16 shell rings S, u16 0; then i16 y[R], u16 count[R]; then i16 x[N], i16 z[N], u8 tone[N],
u8 rgb[3N]. Each ring is closed (its last point joins its first). The first S rings are the body's
slices, one per height from the top down; the rest are the ear flaps. rgb is the colour at full
brightness (max channel 255); tone is the brightness."""
import struct
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from common import OUT_JSON, WORK, load_json, resample, save_json, smooth
from shell import EAR_THICK, Shell, lin_to_srgb, smoothstep

OUT_RINGS = OUT_JSON.parent / "cat-rings.bin"
HEAD_SPACING, BODY_SPACING = 0.15, 0.22
FRONT_DS = (0.05, 0.08)  # point spacing along the front: head, body
BACK_DS = 0.22
# tone from linear luminance: black point, white point, gamma (mid fur ~0.55, muzzle ~1, eyes 0)
Y0, Y1, GAMMA = 0.012, 0.56, 0.44
BACK_DIM = 0.8
FADE = 2.5  # units over which the rings fade out at the bottom, where the video cuts the body
STEP = 1 / 1000

# the fur markings, muzzle edge and pale patches only outlined tone, which the rings now carry;
# the planar silhouette showed as a stray line when turned (the rings give the outline at any angle)
KEEP = ["ears", "eyes", "highlights", "nose", "mouth", "whiskers"]
LIFT = 0.04  # crisp lines sit this far in front of the surface


def tone_of(lin):
    Y = lin @ np.array([0.2126, 0.7152, 0.0722])
    return np.clip((Y - Y0) / (Y1 - Y0), 0, 1) ** GAMMA


def spacing(sh, y):
    t = smoothstep(sh.chin, sh.chin - 3.0, y)
    return HEAD_SPACING + (BODY_SPACING - HEAD_SPACING) * t


def rings(sh):
    out = []
    y = sh.top - 0.5 * HEAD_SPACING
    while y > sh.bottom + 0.05:
        body = smoothstep(sh.chin, sh.chin - 3.0, y)
        P, u, front = sh.ring(y, FRONT_DS[0] + (FRONT_DS[1] - FRONT_DS[0]) * body, BACK_DS)
        lin = np.zeros((len(P), 3))
        lin[front] = sh.colour(P[front, 0], P[front, 1])
        out.append(dict(y=y, P=P, u=u, front=front, lin=lin))
        y -= spacing(sh, y)
    # the back gets a plain fur colour: the front's median along the ring, smoothed over the rings
    plain = np.array([np.median(r["lin"][r["front"] & (np.abs(r["u"]) < 0.85)], 0) for r in out])
    plain = ndi.gaussian_filter1d(plain, 3, axis=0, mode="nearest")
    for r, pc in zip(out, plain):
        P, u, front, lin = r["P"], r["u"], r["front"], r["lin"]
        ends = {s: lin[front][np.argmin(s * P[front, 0])] for s in (-1, 1)}  # leftmost (s=1 picks min x) and rightmost
        back = ~front
        s = 1 - smoothstep(0.55, 1.0, np.abs(u[back]))  # 0 at the silhouette, 1 behind
        side = np.where(P[back, 0] < 0.5 * (P[:, 0].min() + P[:, 0].max()), 1, -1)
        e = np.where(side[:, None] == 1, ends[1], ends[-1])
        lin[back] = (1 - s[:, None]) * e + s[:, None] * pc
        t = tone_of(lin)
        t[back] *= 1 - (1 - BACK_DIM) * s
        t *= smoothstep(sh.bottom, sh.bottom + FADE, r["y"])
        r["tone"], r["rgb"] = t, lin_to_srgb(lin / np.maximum(1e-4, lin.max(1, keepdims=True)))
    return out, ears(sh, [r["y"] for r in out])


def ears(sh, heights):
    """the ear flaps' slices, at the crown's heights: the still's colour in front, its median behind"""
    out = []
    for y in heights:
        for side in (-1, 1):
            e = sh.ear_ring(y, side, FRONT_DS[0])
            if e is None:
                continue
            P, front = e
            lin = np.zeros((len(P), 3))
            lin[front] = sh.colour(P[front, 0], P[front, 1])
            lin[~front] = np.median(lin[front], 0)
            t = tone_of(lin)
            t[~front] *= BACK_DIM
            out.append(dict(y=y, P=P, tone=t, rgb=lin_to_srgb(lin / np.maximum(1e-4, lin.max(1, keepdims=True)))))
    return out


def write_rings(shell, extra, path):
    rs = shell + extra
    R, N = len(rs), sum(len(r["P"]) for r in rs)
    q = lambda v: np.round(np.asarray(v) / STEP).astype("<i2")
    buf = [b"CATR", struct.pack("<HHIfHH", 1, R, N, STEP, len(shell), 0), q([r["y"] for r in rs]).tobytes(), np.array([len(r["P"]) for r in rs], "<u2").tobytes()]
    P = np.vstack([r["P"] for r in rs])
    buf += [q(P[:, 0]).tobytes(), q(P[:, 2]).tobytes()]
    buf.append(np.round(255 * np.concatenate([r["tone"] for r in rs])).astype(np.uint8).tobytes())
    buf.append(np.round(255 * np.vstack([r["rgb"] for r in rs])).astype(np.uint8).tobytes())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(b"".join(buf))
    return R, N, Path(path).stat().st_size


def lines(sh):
    """the traced 2D lines, in units, lifted onto the front of the shell"""
    groups = {}
    right = [np.array(p) for p in load_json(WORK / "whiskers_right.json")]  # whiskers.py
    traced = {**sh.cv.groups, "whiskers": sh.cv.groups.get("whiskers", []) + right}
    for g in KEEP:
        out = []
        for p in traced.get(g, []):
            x, y = sh.ux(p[:, 0]), sh.uy(p[:, 1])
            if g == "whiskers":
                # whiskers stand out from the muzzle at the depth of their root (the end nearer the nose)
                i = 0 if abs(x[0]) < abs(x[-1]) else len(x) - 1
                z = np.full(len(x), sh.front_z(x[[i]], y[i])[0] + 0.1)
            else:
                z = np.array([surface_z(sh, xi, yi, g == "ears") for xi, yi in zip(x, y)]) + LIFT
            out.append(np.column_stack([x, y, z]))
        groups[g] = tidy(g, out)
    # a glint is a filled white dot: its outline plus two smaller copies inside
    groups["highlights"] += [np.round(c + (p - c) * f, 3) for p in groups["highlights"] for c in [p.mean(0)] for f in (0.6, 0.25)]
    return groups


def surface_z(sh, x, y, ear):
    """the front of the shell under (x, y); ear lines beyond the crown go on the ear flap's front"""
    xl, xr = sh.extent(y)
    if ear and (x < xl or x > xr) and sh.ear_span(y, 1 if x > 0 else -1):
        return sh.ear_z(x, y) + 0.35 * EAR_THICK
    return sh.front_z(np.clip([x], xl, xr), y)[0]


def tidy(g, lines):
    keep = []
    for p in lines:
        closed = len(p) > 3 and np.linalg.norm(p[0] - p[-1]) < 0.05
        q = resample(p, 0.02)
        q = smooth(q, 3 if g in ("highlights", "eyes") else 5, closed)
        q = resample(q, 0.05 if g == "highlights" else 0.1)
        if closed:
            q[-1] = q[0]
        if len(q) >= 3:
            keep.append(np.round(q, 3))
    return keep


def main():
    sh = Shell()
    R, N, size = write_rings(*rings(sh), OUT_RINGS)
    print(f"rings {R}, points {N}, {size} bytes")
    groups = lines(sh)
    doc = {"version": 1, "units": "head width = 10", "groups": [{"name": g, "lines": [p.ravel().tolist() for p in groups[g]]} for g in KEEP if groups.get(g)]}
    save_json(OUT_JSON, doc)
    save_json(WORK / "export_info.json", dict(px_per_unit=float(sh.S), centre_y=float(sh.cy), mid_x=float(sh.mid), chin=float(sh.chin), top=float(sh.top), bottom=float(sh.bottom)))
    print("lines", {g: (len(v), sum(len(p) for p in v)) for g, v in groups.items()}, OUT_JSON.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
