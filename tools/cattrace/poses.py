"""The singing throat as blendable poses for the page: `src/cat/throat-poses.generated.json`.

Reads every frame of the throat singing (`throat.ts --sing`: work/sing/throat-frames.{json,bin}) and
the rest pose (`src/cat/throat.generated.json`). Every line keeps its point count in every frame,
except the trachea's lowest rings, which appear as the larynx rises; those are filled by the head's
own rule (each ring one step below the one above), so every frame is one vector of points.

Each part of the throat (tongue, airway, soft palate, epiglottis, larynx) gets its own blend: its mean
pose plus K weighted offset poses (a principal-component basis), with K chosen per part to make the
file smallest. Any point the blend still puts more than FIX units from the truth is stored exactly
for that frame, so no point is off by more than FIX. Positions, offsets and weights are int16, as
base64. The page (src/cat/poses.ts) decodes it the same way; this script measures that decode
against the truth and checks every frame, and every half frame between, stays inside the cat's shell.
  $PY poses.py
"""
import base64
import json
import struct

import numpy as np
from matplotlib.path import Path

from common import REPO, WORK

SING = WORK / "sing"
CAT = REPO / "src" / "cat"
OUT = CAT / "throat-poses.generated.json"
PX = 43.07  # px per unit in the 728 px bundle's view
FIX = 3 / PX
Q = 1 / 2048  # position step (units)
MAX_K = 40


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes()).decode()


def kind(l):
    return (l["part"], l["color"], l["width"], bool(l.get("hot")), l["n"])


def shell_slices():
    """the body's slices of cat-rings.bin (format in export.py): [(y, xz outline)]"""
    b = (CAT / "cat-rings.bin").read_bytes()
    R, N = struct.unpack_from("<HI", b, 6)
    step, = struct.unpack_from("<f", b, 12)
    shell, = struct.unpack_from("<H", b, 16)
    ys = np.frombuffer(b, "<i2", R, 20) * step
    cnt = np.frombuffer(b, "<u2", R, 20 + 2 * R)
    o = 20 + 4 * R
    xs, zs = np.frombuffer(b, "<i2", N, o) * step, np.frombuffer(b, "<i2", N, o + 2 * N) * step
    s0 = np.concatenate([[0], np.cumsum(cnt.astype(np.int64))])
    return [(ys[r], np.stack([xs[s0[r]:s0[r + 1]], zs[s0[r]:s0[r + 1]]], 1)) for r in range(shell)]


def inside(p, slices):
    """how far inside the shell each point is (negative: outside), as throat.ts's inside(): the nearest slice by height"""
    sy = np.array([y for y, _ in slices])
    near = np.abs(sy[None, :] - p[:, 1:2]).argmin(1)
    d = np.empty(len(p))
    for k in np.unique(near):
        m = near == k
        poly, q = slices[k][1], p[m][:, [0, 2]]
        e = np.roll(poly, 1, 0) - poly
        t = np.clip(((q[:, None] - poly[None]) * e[None]).sum(2) / np.maximum((e * e).sum(1), 1e-12), 0, 1)
        dist = np.linalg.norm(q[:, None] - poly[None] - t[..., None] * e[None], axis=2).min(1)
        d[m] = np.where(Path(poly).contains_points(q), dist, -dist)
    return d


def main():
    meta = json.loads((SING / "throat-frames.json").read_text())
    rest = json.loads((CAT / "throat.generated.json").read_text())
    F, P, L = meta["frames"], meta["points"], meta["lines"]
    ns = np.array([l["n"] for l in L])
    st = np.concatenate([[0], np.cumsum(ns)])
    pts = np.fromfile(SING / "throat-frames.bin", np.float32).reshape(F, P, 3).astype(np.float64)

    # the trachea's C rings: every one is the one above moved down a step
    tr = [i for i, l in enumerate(L) if l["part"] == "larynx" and l["color"] == "#1f5f8c" and l["n"] == 21]
    step = pts[0, st[tr[1]]] - pts[0, st[tr[0]]]
    for a, b in zip(tr, tr[1:]):
        ok = ~np.isnan(pts[:, st[b]:st[b + 1]]).any((1, 2))
        assert np.abs(pts[ok, st[b]:st[b + 1]] - pts[ok, st[a]:st[a + 1]] - step).max() < 1e-4, "trachea rings are not a step apart"
        pts[~ok, st[b]:st[b + 1]] = pts[~ok, st[a]:st[a + 1]] + step
    # the trachea ends at the neck (its side lines' lower end), the same in every frame
    sides = [i for i, l in enumerate(L) if l["part"] == "larynx" and l["color"] == "#1f5f8c" and l["n"] == 2]
    ends = pts[:, st[sides[0]] + 1, 1]
    assert np.ptp(ends) < 1e-5
    bottom = float(ends[0])
    assert not np.isnan(pts).any()

    # the rest pose in the same layout: its lines in order, the missing trachea rings by the rule
    j, rest_of = 0, []
    for l in L:
        if j < len(rest["lines"]) and kind({**rest["lines"][j], "n": len(rest["lines"][j]["p"]) // 3}) == kind(l):
            assert abs(rest["lines"][j]["alpha"] - l["alpha"]) < 1e-3
            rest_of.append(j)
            j += 1
        else:
            rest_of.append(None)
    assert j == len(rest["lines"]) and all(r is not None or i in tr for i, r in enumerate(rest_of))
    rest_pts = np.zeros((P, 3))
    for i, r in enumerate(rest_of):
        rest_pts[st[i]:st[i + 1]] = np.array(rest["lines"][r]["p"]).reshape(-1, 3) if r is not None else rest_pts[st[i - 1]:st[i]] + step

    # ---- a blend per part, K chosen for the smallest file
    part = np.repeat([l["part"] for l in L], ns)
    X = pts.reshape(F, -1)
    dec = np.zeros_like(pts)
    groups, report = [], []
    for name in dict.fromkeys(l["part"] for l in L):
        idx = np.flatnonzero(part == name)
        Xg = pts[:, idx].reshape(F, -1)
        mean = np.round(Xg.mean(0) / Q) * Q
        u, s, vt = np.linalg.svd(Xg - mean, full_matrices=False)
        best = None
        for k in range(0, min(MAX_K, len(s)) + 1):
            e = np.linalg.norm((mean + (u[:, :k] * s[:k]) @ vt[:k] - Xg).reshape(F, -1, 3), axis=2)
            size = (k + 1) * Xg.shape[1] * 2 + F * k * 2 + 8 * int((e > FIX).sum())
            if best is None or size < best[0]:
                best = (size, k)
        k = best[1]
        B, W = vt[:k], u[:, :k] * s[:k]
        bs = np.maximum(np.abs(B).max(1), 1e-12) / 32767
        ws = np.maximum(np.abs(W).max(0), 1e-12) / 32767
        Bq, Wq = np.round(B / bs[:, None]).astype(np.int16), np.round(W / ws).astype(np.int16)
        # decoded exactly as the page does it, in float32
        Bf = (Bq.astype(np.float32) * bs[:, None].astype(np.float32))
        Wf = (Wq.astype(np.float32) * ws.astype(np.float32))
        dec[:, idx] = (mean.astype(np.float32) + Wf @ Bf).reshape(F, -1, 3)
        e = np.linalg.norm(dec[:, idx] - pts[:, idx], axis=2)
        report.append(f"{name}: {len(idx)} points, K {k}, blend alone max {e.max() * PX:.1f} px, p99 {np.percentile(e, 99) * PX:.2f} px")
        groups.append({
            "part": name,
            "points": b64(idx.astype(np.uint16)),
            "k": k,
            "mean": b64(np.round(mean / Q).astype(np.int16)),
            "basis": b64(Bq),
            "basisScale": bs.tolist(),
            "weights": b64(Wq),
            "weightScale": ws.tolist(),
        })
    blend_err = np.linalg.norm(dec - pts, axis=2)
    # ---- the points still off by more than FIX, exactly
    fixf, fixp = np.nonzero(blend_err > FIX)
    fixv = np.round(pts[fixf, fixp] / Q).astype(np.int16)
    dec[fixf, fixp] = fixv * Q
    at = np.searchsorted(fixf, np.arange(F + 1)).astype(np.uint32)
    err = np.linalg.norm(dec - pts, axis=2)

    lines = [{k: v for k, v in {"part": l["part"], "color": l["color"], "width": l["width"], "alpha": l["alpha"], "hot": l.get("hot"), "fade": l.get("fade"), "n": l["n"], "rest": rest_of[i], "trachea": True if i in tr else None}.items() if v is not None} for i, l in enumerate(L)]
    out = {
        "version": 1,
        "note": "Generated by tools/cattrace/poses.py from throat.ts --sing; never edit. Cat units.",
        "fps": meta["fps"],
        "frames": F,
        "q": Q,
        # the trachea's rings are a step apart and end at the neck; a ring fades in over the half step above the end
        "trachea": {"step": np.round(step, 5).tolist(), "end": round(bottom, 5)},
        "lines": lines,
        "groups": groups,
        "fix": {"at": b64(at), "point": b64(fixp.astype(np.uint16)), "value": b64(fixv)},
    }
    text = json.dumps(out, separators=(",", ":"))
    OUT.write_text(text + "\n")

    # ---- inside the cat: every frame and every half frame between, as the page draws them (trachea rings that show)
    slices = shell_slices()
    ring_y = np.stack([dec[:, st[i], 1] for i in tr], 1)
    visible = np.ones((F, P), bool)
    for c, i in enumerate(tr):
        visible[:, st[i]:st[i + 1]] = (ring_y[:, c] > bottom)[:, None]
    mids = (dec[:-1] + dec[1:]) / 2
    margins = []
    for poses, vis in ((dec, visible), (mids, visible[:-1] | visible[1:])):
        m = np.full(vis.shape, np.inf)
        m[vis] = inside(poses[vis], slices)
        margins.append(m)
    mf = margins[0]
    f, p = np.unravel_index(mf.argmin(), mf.shape)
    line = np.searchsorted(st, p, "right") - 1
    rest_m = inside(np.concatenate([rest_pts[st[i]:st[i + 1]] for i, r in enumerate(rest_of) if r is not None]), slices).min()
    # (the rest file is rounded to 0.001)
    hidden = [rest_pts[st[i], 1] <= bottom + 2e-3 for i in tr if rest_of[i] is None]
    assert all(hidden), "a trachea ring the rest pose doesn't draw would show"

    print(f"{OUT}: {len(text)} bytes, {sum(g['k'] for g in groups)} poses in {len(groups)} parts, {len(fixf)} exact points")
    for r in report:
        print("  " + r)
    print(f"  blend alone: max {blend_err.max() * PX:.1f} px, p99 {np.percentile(blend_err, 99) * PX:.2f} px, within 3 px {100 * (blend_err <= FIX).mean():.2f}%")
    print(f"  with the exact points: max {err.max() * PX:.2f} px ({err.max():.4f} units), mean {err.mean() * PX:.3f} px, at {PX} px per unit")
    print(f"  rest pose against frame 0: max {np.linalg.norm(rest_pts - pts[0], axis=1).max() * PX:.1f} px")
    print(f"  inside the cat: frames {mf.min():.3f} units (frame {f}, {L[line]['part']} line {line}), half frames {margins[1].min():.3f}, rest {rest_m:.3f}; outside in {(mf < 0).any(1).sum()} frames")


if __name__ == "__main__":
    main()
