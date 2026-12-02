"""The mouth and eye shapes at their extremes, traced from the frames and placed on the cat:
`src/cat/motion-shapes.generated.json`, and `report/motion/shapes.png` to check them.

The frames are picked from the track (`motion-track.generated.json`): near frontal close-ups
(|yaw|, |pitch| small) at the measure's extreme. Each is normalised by its nose as in
motion_track.py, traced there, and lifted from base px to units like the round-1 trace: the mouth
onto the shell's front (0.04 in front of it), the lids onto their eyeball (`cat-wire.json` "eyes").

Correspondence: every shape of one feature has the same number of points and the same rule.
- Mouth loops (outline and dark inside): MOUTH_N points, evenly spaced by length, starting at the
  top on the nose's midline, going first towards +x (the viewer's right). rest, half and open
  correspond point for point.
- Teeth: closed loops of TOOTH_N points, each with `anchor`, the index of the open outline's point
  it hangs from; they move with that point and show only when the mouth is open.
- Eye loops: EYE_N points, 0 at the inner corner (nearest the nose), along the upper lid to the
  outer corner at EYE_N / 2, back along the lower lid. rest is cat-wire's lid ellipse resampled so;
  shut and squint are traced and then moved (a similarity per eye) so their corners sit on rest's
  corners. A shut eye's upper and lower lids lie on the same line.
"""
import json

import cv2
import numpy as np

from common import REPO, REPORT, resample, save_json, smooth
from motion_common import MOTION, colour, gray
from motion_track import MOUTH_BOX, Tracker, ink, nose_tuple
from wire import on_face

SRC = REPO / "src" / "cat"
OUT = SRC / "motion-shapes.generated.json"
MOUTH_N, EYE_N, TOOTH_N = 64, 48, 12
DARK_OUT, DARK_IN = 0.45, 0.8  # darkness of the lips' outline and of the inside


def units(sh, P):
    """base px (480) -> units (x, y)"""
    P = np.asarray(P, float) * 2
    return np.column_stack([sh.ux(P[:, 0]), sh.uy(P[:, 1])])


def loop_rule(P, n, mid_x, start_top=True):
    """a closed loop resampled to n points by length, from its top near x = mid_x, towards +x first"""
    P = np.asarray(P, float)
    if np.sum((P[:-1, 0] - P[1:, 0]) * (P[:-1, 1] + P[1:, 1])) > 0:
        P = P[::-1]
    # P is now anticlockwise in (x, y up); clockwise as seen (towards +x from the top) is its reverse
    P = P[::-1]
    near = np.abs(P[:, 0] - mid_x) < max(0.15, 0.1 * np.ptp(P[:, 0]))
    i0 = int(np.argmax(np.where(near, P[:, 1], -np.inf))) if near.any() else int(np.argmax(P[:, 1]))
    P = np.roll(P, -i0, axis=0)
    Q = resample(np.vstack([P, P[:1]]), 1e-3)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n + 1)[:-1]
    return np.column_stack([np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])])


def contour(mask):
    c, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(c, key=cv2.contourArea)[:, 0, :].astype(float) if c else None


def mouth_trace(tr, i):
    """outline, inside and teeth of the mouth in frame i, in base px"""
    g = gray(i)
    r = tr.last_rows[i]
    M = tr.to_base(nose_tuple(r))
    w = cv2.warpAffine(g, M, (480, 480), flags=cv2.INTER_LINEAR, borderValue=255).astype(np.float32)
    x0, x1, y0, y1 = MOUTH_BOX
    d, fur = ink(w[y0:y1, x0:x1])
    out = {}
    for name, thr in (("outline", DARK_OUT), ("inside", DARK_IN)):
        m = d > thr
        wide = m.sum(1) >= (24 if name == "outline" else 6)
        m &= wide[:, None]
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab = cv2.connectedComponents(m)
        if n < 2:
            return None
        big = 1 + int(np.argmax([(lab == k).sum() for k in range(1, n)]))
        filled = cv2.morphologyEx((lab == big).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        out[name] = smooth(contour(filled) + [x0, y0], 2, closed=True)
        out[name + "_mask"] = filled
    # teeth: pale specks inside the outline
    box = w[y0:y1, x0:x1]
    inner = cv2.erode(out["outline_mask"], np.ones((3, 3), np.uint8)).astype(bool)
    pale = inner & (box > 0.78 * fur)
    n, lab, st, _ = cv2.connectedComponentsWithStats(pale.astype(np.uint8), 8)
    out["teeth"] = [smooth(contour(lab == k) + [x0, y0], 1, closed=True) for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 10]
    # tongue: a pink patch inside
    lab_c = cv2.cvtColor(cv2.warpAffine(colour(i), M, (480, 480), borderValue=(255, 255, 255)), cv2.COLOR_BGR2LAB)[y0:y1, x0:x1]
    pink = inner & (lab_c[..., 1] > 150) & (lab_c[..., 0] > 60)
    out["tongue_area"] = float(pink.sum()) / max(1, inner.sum())
    return out


def eye_trace(tr, i, e):
    """the eye's dark shape in frame i: per column, the top and bottom of its longest dark run (base px)"""
    r = tr.last_rows[i]
    m = tr.measure(gray(i), nose_tuple(r))["eyes"][e]
    mm, x0, y0 = m["mask"]
    cols = [c for c in range(mm.shape[1]) if mm[:, c].any()]
    top, bot = [], []
    for c in cols:
        col = np.nonzero(mm[:, c])[0]
        p = max(np.split(col, np.nonzero(np.diff(col) > 1)[0] + 1), key=len)
        top.append((c + x0, p[0] + y0))
        bot.append((c + x0, p[-1] + y0 + 1))
    top, bot = np.array(top, float), np.array(bot, float)
    # the tear line hooks down at the inner end: split where the lid's edges jump, keep the longest piece
    jump = (np.abs(np.diff(top[:, 1])) > 4) | (np.abs(np.diff(bot[:, 1])) > 4)
    pieces = np.split(np.arange(len(top)), np.nonzero(jump)[0] + 1)
    run = max(pieces, key=len)
    return top[run[0]:run[-1] + 1], bot[run[0]:run[-1] + 1]


def on_ball(P, eye):
    c, r = np.array(eye["c"]), eye["r"] * 1.03
    z = c[2] + np.sqrt(np.maximum(0, r * r - (P[:, 0] - c[0]) ** 2 - (P[:, 1] - c[1]) ** 2))
    return np.column_stack([P, z])


def eye_rule(upper, lower, inner_first):
    """upper and lower lids (corner to corner, both from the same end) -> EYE_N points"""
    half = EYE_N // 2
    up = resample_n(upper, half + 1)
    lo = resample_n(lower, half + 1)
    if not inner_first:
        up, lo = up[::-1], lo[::-1]
    return np.vstack([up, lo[::-1][1:-1]])


def resample_n(P, n):
    P = np.asarray(P, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])])


def snap(P, a, b, A, B):
    """the similarity taking a, b onto A, B, applied to P (2D)"""
    za, zb, zA, zB = (complex(*v) for v in (a, b, A, B))
    m = (zB - zA) / (zb - za)
    Z = (P[:, 0] + 1j * P[:, 1] - za) * m + zA
    return np.column_stack([Z.real, Z.imag])


def pick(track, keys, want, yaw=8, pitch=12, size_min=0.7, frames=None, n=1):
    """the frame (1-based) nearest `want` on all `keys`, among near frontal, steady ones"""
    v = np.array([track[k] for k in keys], float)
    ok = (np.abs(track["yaw"]) < yaw) & (np.abs(track["pitch"]) < pitch) & (np.array(track["size"]) > size_min)
    ok &= np.array(track["conf_pose"]) >= 0.5
    if frames is not None:
        ok &= np.isin(np.arange(1, len(ok) + 1), frames)
    # steady: the measure barely moves over the frames round it
    steady = np.abs(np.gradient(v, axis=1)).max(0) < 0.05
    score = -np.abs(v - want).max(0)
    score[~(ok & steady)] = -np.inf
    return int(np.argmax(score)) + 1 if n == 1 else [int(i) + 1 for i in np.argsort(-score)[:n] if np.isfinite(score[i])]


def whole_eyes(tr, frames):
    """of the candidate frames, the one whose traced lids run furthest corner to corner"""
    def reach(f):
        return min(np.ptp(eye_trace(tr, f, e)[0][:, 0]) / tr.base_width[e] for e in (0, 1))
    return max(frames, key=reach)


def main():
    track = json.loads((SRC / "motion-track.generated.json").read_text())
    wire = json.loads((SRC / "cat-wire.json").read_text())
    raw = json.loads((MOTION / "raw.json").read_text())
    tr = Tracker()
    tr.last_rows = {r["frame"]: r for r in raw}
    sh = tr.b.sh
    mid = units(sh, [tr.nose_base])[0, 0]
    groups, meta = [], {}

    def put(name, lines, **info):
        groups.append({"name": name, "lines": [np.round(np.asarray(L), 3).ravel().tolist() for L in lines]})
        if info:
            meta[name] = info

    # -- mouth
    mouth = np.array(track["mouth"])
    f_open = pick(track, ["mouth"], 1.0)
    f_half = pick(track, ["mouth"], 0.5)
    shapes = {}
    for name, f in (("rest", 33), ("half", f_half), ("open", f_open)):
        t = mouth_trace(tr, f)
        loops = [on_face(sh, loop_rule(units(sh, t[k]), MOUTH_N, mid)) for k in ("outline", "inside")]
        shapes[name] = (t, loops)
        info = dict(frame=f, at=round(float(mouth[f - 1]), 3), tongue_share=round(t["tongue_area"], 3))
        put(f"mouth.{name}", loops, **info)
    t, loops = shapes["open"]
    teeth, anchors = [], []
    for tooth in t["teeth"]:
        T = units(sh, tooth)
        Tl = on_face(sh, loop_rule(T, TOOTH_N, T[:, 0].mean()))
        Tl[:, 2] += 0.02
        teeth.append(Tl)
        anchors.append(int(np.argmin(np.linalg.norm(loops[0][:, :2] - T.mean(0), axis=1))))
    put("mouth.open.teeth", teeth, anchors=anchors)
    # is the half-open mouth just the wide one scaled? (both scaled to the same box, mean gap)
    a, b = shapes["half"][1][0][:, :2], shapes["open"][1][0][:, :2]
    nrm = lambda P: (P - P.mean(0)) / np.ptp(P, 0)
    meta["mouth.half"]["gap_to_scaled_open"] = round(float(np.mean(np.linalg.norm(nrm(a) - nrm(b), axis=1))), 3)

    # -- eyes: rest from cat-wire's lids, shut and squint traced
    lids = next(g for g in wire["groups"] if g["name"] == "lids")["lines"]
    balls = wire["eyes"]
    # shut: squeezed shut, frontal; squint: the frowning slit of shot 412-489
    f_shut = whole_eyes(tr, pick(track, ["eye_l", "eye_r"], 0.0, size_min=0.45, n=20))
    f_sq = whole_eyes(tr, pick(track, ["eye_l", "eye_r"], 0.25, pitch=25, frames=range(412, 490), n=10))
    for e, side in ((0, "left"), (1, "right")):
        # cat-wire lists the viewer's right eye first
        k = 1 if side == "left" else 0
        L = np.array(lids[k]["p"]).reshape(-1, 3)[:-1]
        ball = balls[k]
        ia, ib = int(np.argmin(np.abs(L[:, 0]))), int(np.argmax(np.abs(L[:, 0])))
        # split the ellipse at its corners into upper and lower lids, both from the inner corner
        n = len(L)
        path1 = [L[(ia + j) % n] for j in range((ib - ia) % n + 1)]
        path2 = [L[(ia - j) % n] for j in range((ia - ib) % n + 1)]
        up, lo = (path1, path2) if np.mean(np.array(path1)[:, 1]) > np.mean(np.array(path2)[:, 1]) else (path2, path1)
        rest2 = eye_rule(np.array(up)[:, :2], np.array(lo)[:, :2], True)
        A, B = rest2[0], rest2[EYE_N // 2]
        out = {"rest": on_ball(rest2, ball)}
        for name, f in (("shut", f_shut), ("squint", f_sq)):
            top, bot = eye_trace(tr, f, e)
            top_u, bot_u = units(sh, top), units(sh, bot)
            # inner corner first: for the viewer's left eye the inner end is at +x
            if side == "left":
                top_u, bot_u = top_u[::-1], bot_u[::-1]
            if name == "shut":
                line = (top_u + bot_u) / 2
                line = smooth(resample(line, 0.02), 4)
                upper = lower = line
            else:
                upper, lower = smooth(resample(top_u, 0.02), 4), smooth(resample(bot_u, 0.02), 4)
                a_, b_ = (upper[0] + lower[0]) / 2, (upper[-1] + lower[-1]) / 2
                upper = np.vstack([a_, upper, b_])
                lower = np.vstack([a_, lower, b_])
            P = eye_rule(upper, lower, True)
            P = snap(P, P[0], P[EYE_N // 2], A, B)
            out[name] = on_ball(P, ball)
        put(f"eye.{side}.rest", [out["rest"]])
        put(f"eye.{side}.shut", [out["shut"]], frame=f_shut)
        key = "eye_l" if side == "left" else "eye_r"
        put(f"eye.{side}.squint", [out["squint"]], frame=f_sq, at=round(float(track[key][f_sq - 1]), 3))

    doc = {"version": 1, "units": "head width = 10", "note": "extreme mouth and lid shapes; correspondence rules in tools/cattrace/motion_shapes.py and report/motion/RESULT.md", "groups": groups, "meta": meta}
    save_json(OUT, doc)
    print(OUT, OUT.stat().st_size, "bytes", {g["name"]: [len(l) // 3 for l in g["lines"]] for g in groups}, meta)
    sheet(tr, shapes, {"shut": f_shut, "squint": f_sq})


def sheet(tr, shapes, eye_frames):
    """the traced shapes over their frames (nose-normalised), to check the tracing"""
    tiles = []
    meta = json.loads(OUT.read_text())["meta"]
    for name in ("rest", "half", "open"):
        t, _ = shapes[name]
        f = meta[f"mouth.{name}"]["frame"]
        w = cv2.warpAffine(colour(f), tr.to_base(nose_tuple(tr.last_rows[f])), (480, 480), borderValue=(255, 255, 255))
        cv2.polylines(w, [np.int32(t["outline"] * 4)], True, (255, 0, 255), 1, cv2.LINE_AA, 2)
        cv2.polylines(w, [np.int32(t["inside"] * 4)], True, (255, 255, 0), 1, cv2.LINE_AA, 2)
        for th in t["teeth"]:
            cv2.polylines(w, [np.int32(th * 4)], True, (0, 255, 0), 1, cv2.LINE_AA, 2)
        cv2.putText(w, f"mouth {name} f{f}", (6, 20), 0, 0.6, (0, 0, 255), 2)
        tiles.append(w[250:490, 100:400])
    for name, f in eye_frames.items():
        w = cv2.warpAffine(colour(f), tr.to_base(nose_tuple(tr.last_rows[f])), (480, 480), borderValue=(255, 255, 255))
        for e in (0, 1):
            top, bot = eye_trace(tr, f, e)
            cv2.polylines(w, [np.int32(top * 4)], False, (255, 0, 255), 1, cv2.LINE_AA, 2)
            cv2.polylines(w, [np.int32(bot * 4)], False, (255, 255, 0), 1, cv2.LINE_AA, 2)
        cv2.putText(w, f"eyes {name} f{f}", (66, 150), 0, 0.6, (0, 0, 255), 2)
        tiles.append(w[130:370, 60:360])
    (REPORT / "motion").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(REPORT / "motion" / "shapes.png"), np.hstack([cv2.resize(t, (300, 240)) for t in tiles]))


if __name__ == "__main__":
    main()
