"""The kitten's motion track for the page: `src/cat/motion-track.generated.json`, from
`work/motion/raw.json` (motion_track.py). Also `report/motion/curves.png`: every measure, raw and
kept, with the cuts, and the other ways each was measured.

Per frame (666, at 30 fps; the video has 665, the last is repeated to match the sing track):
- mouth 0..1: the dark area under the nose, 0 at frame 33's (the base pose), 1 at the clip's widest;
- eye_l, eye_r 0..1: the dark shape's height across each eye's middle, 1 at frame 33's, 0 a shut
  lid's line; eye_l is the viewer's left (x < 0);
- yaw, pitch, roll (degrees) from the outline fit, relative to the base pose;
- x, y, size: where the head's origin is in the frame (0..1 of its width and height, y down) and
  how wide the head is (10 units) as a share of the frame's width;
- conf_mouth, conf_eyes, conf_pose 0..1; shot, and the cuts (first frame of each shot, 1-based).
Each measure is smoothed within a shot only, never across a cut.
"""
import json

import numpy as np
from scipy import ndimage as ndi

from common import REPO, REPORT, WORK, save_json
from motion_common import BASE, CUTS, MOTION, N, REF_SCALE

OUT = REPO / "src" / "cat" / "motion-track.generated.json"
FRAMES = 666
H_SHUT = 9.0  # base px: a shut lid's dark line, as the eye measure sees it
TURNED = 0.93
WIDE = 0.45  # nose zoom under this: the wide shots


def by_shot(v, f, shots):
    """apply f to each shot's stretch of v"""
    out = np.array(v, float)
    for s in np.unique(shots):
        m = shots == s
        out[m] = f(out[m])
    return out


def median(v, n):
    return ndi.median_filter(v, size=min(n, len(v)), mode="nearest") if len(v) > 2 else v


def gauss(v, s):
    return ndi.gaussian_filter1d(v, s, mode="nearest") if len(v) > 3 else v


def fill(v, ok):
    """values where not ok: linear between the nearest ok ones"""
    v = np.array(v, float)
    idx = np.arange(len(v))
    if ok.sum() == 0:
        return v
    return np.where(ok, v, np.interp(idx, idx[ok], v[ok]))


def main():
    raw = json.loads((MOTION / "raw.json").read_text())
    n = len(raw)
    shots = np.array([r["shot"] for r in raw])
    score = np.array([r["nose"]["score"] for r in raw])
    scale = np.array([r["nose"]["scale"] for r in raw])
    turned = score < TURNED
    # fast blur: the nose's zoom jumps against its neighbours in the shot
    jump = np.zeros(n, bool)
    for i in range(1, n - 1):
        if shots[i - 1] == shots[i] == shots[i + 1]:
            jump[i] = abs(np.log(scale[i] / np.sqrt(scale[i - 1] * scale[i + 1]))) > 0.12
    bad = turned | jump

    # -- mouth
    area = np.array([r["mouth"]["area"] for r in raw])
    a0 = float(np.median(area[BASE - 5:BASE + 4]))
    a1 = float(np.percentile(area[~bad], 99.5))
    mouth = np.clip((area - a0) / (a1 - a0), 0, 1)
    mouth = fill(mouth, ~bad)
    mouth = by_shot(mouth, lambda v: median(v, 3), shots)
    conf_mouth = np.where(turned, 0.2, np.where(jump, 0.4, 1.0))

    # -- eyes
    h = np.array([[e["h"] for e in r["eyes"]] for r in raw], float)
    h0 = h[BASE - 1]
    # an eye counts when its dark shape spans most of its width at the base pose (not the tear line alone)
    w0 = [e["width"] for e in raw[BASE - 1]["eyes"]]
    found = np.array([[e["a"] is not None and e["width"] >= 0.7 * w0[k] for k, e in enumerate(r["eyes"])] for r in raw])
    eyes = np.clip((h - H_SHUT) / (h0 - H_SHUT), 0, 1)
    # in the wide shots an eye is a few px tall and blur merges it with the stripes round it
    wide = scale < WIDE
    conf_eyes = np.where(wide, 0.5, 1.0)
    # turned well away (the outline's raw yaw) the boxes miss the eyes; in the turn both are shut lines
    away = np.abs([r["outline"]["pose"][0] for r in raw]) > 28
    for e in (0, 1):
        ok = found[:, e] & ~bad & ~away
        eyes[turned, e] = 0.0
        eyes[:, e] = fill(eyes[:, e], ok | turned)
        eyes[:, e] = by_shot(eyes[:, e], lambda v: gauss(median(v, 7), 0.8), shots)
        eyes[wide, e] = by_shot(eyes[:, e], lambda v: median(v, 15), shots)[wide]
        conf_eyes = np.minimum(conf_eyes, np.where(ok, 1.0, 0.3))
    # the turned stretch: the boxes miss the eyes; in the frames both are shut lines throughout
    eyes[turned] = 0.0
    conf_eyes[turned] = 0.3

    # -- head pose
    P = np.array([r["outline"]["pose"] for r in raw], float)
    cost = np.array([r["outline"]["cost"] for r in raw])
    conf_pose = by_shot(np.clip(1.3 - cost, 0.3, 1.0), lambda v: median(v, 7), shots)
    conf_pose = np.where(turned, np.minimum(conf_pose, 0.5), conf_pose)
    conf_pose = np.where(jump, np.minimum(conf_pose, 0.4), conf_pose)
    pose = P.copy()
    for j, (med, sig) in enumerate([(5, 1.5), (5, 1.5), (3, 1.0), (3, 1.0), (3, 1.0), (3, 1.0)]):
        pose[:, j] = by_shot(P[:, j], lambda v: gauss(median(v, med), sig), shots)

    def pad(v, nd=3):
        v = np.concatenate([v, v[-1:].repeat(FRAMES - n, 0)]) if FRAMES > n else v
        return np.round(v, nd).tolist()

    track = {
        "version": 1,
        "fps": 30,
        "frames": FRAMES,
        "note": "kitten motion per frame, measured from the video (tools/cattrace/motion_*.py); see report/motion/RESULT.md",
        "pose": "Euler order YXZ (three.js), degrees, relative to the base pose (frame 33); +yaw nose to the viewer's right, +pitch nose down, +roll anticlockwise as seen; pivot at the origin (mid-head)",
        "cuts": CUTS,
        "shot": pad(shots, 0),
        "mouth": pad(mouth, 2),
        "eye_l": pad(eyes[:, 0], 2),
        "eye_r": pad(eyes[:, 1], 2),
        "yaw": pad(pose[:, 0], 1),
        "pitch": pad(pose[:, 1], 1),
        "roll": pad(pose[:, 2], 1),
        "x": pad(pose[:, 4] / 480, 4),
        "y": pad(pose[:, 5] / 480, 4),
        "size": pad(10 * pose[:, 3] / 480, 4),
        "conf_mouth": pad(conf_mouth, 1),
        "conf_eyes": pad(conf_eyes, 1),
        "conf_pose": pad(conf_pose, 1),
    }
    track["shot"] = [int(v) for v in track["shot"]]
    OUT.write_text(json.dumps(track, separators=(",", ":")))
    print(OUT, OUT.stat().st_size, "bytes", f"mouth area base {a0:.0f} widest {a1:.0f}; eye h base {h0}")
    curves(raw, track, dict(area=area, h=h, bad=bad, P=P))


def curves(raw, track, d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(raw)
    f = np.arange(1, n + 1)
    T = {k: np.array(v[:n]) for k, v in track.items() if isinstance(v, list) and len(v) == track["frames"]}
    sing = json.loads((WORK / "sing" / "mouth.json").read_text())
    so = np.array([r["open"] for r in sing])[:n]
    mk = np.array([r["marks"]["pose"] if r["marks"] else [np.nan] * 6 for r in raw])
    nroll = np.array([r["nose"]["roll"] for r in raw])
    fig, ax = plt.subplots(7, 1, figsize=(24, 22), sharex=True)
    mh = np.array([r["mouth"]["h"] for r in raw])
    ax[0].plot(f, T["mouth"], "k", lw=1.5, label="mouth (kept: dark area)")
    ax[0].plot(f, mh / np.percentile(mh, 99.5), alpha=0.5, label="dark rows' height")
    ax[0].plot(f, so / np.percentile(so, 99.5), alpha=0.5, label="sing_mouth.py (no roll)")
    ax[1].plot(f, T["eye_l"], label="eye_l")
    ax[1].plot(f, T["eye_r"], label="eye_r")
    for j, name in enumerate(("yaw", "pitch", "roll")):
        ax[2 + j].plot(f, T[name], "k", lw=1.5, label=f"{name} (kept: outline)")
        ax[2 + j].plot(f, d["P"][:, j], alpha=0.4, label="outline, raw")
        ax[2 + j].plot(f, mk[:, j], alpha=0.5, label="landmarks")
    ax[4].plot(f, nroll, alpha=0.5, label="nose template roll")
    ax[5].plot(f, T["size"], label="size")
    ax[5].plot(f, T["x"], label="x")
    ax[5].plot(f, T["y"], label="y")
    for k in ("conf_mouth", "conf_eyes", "conf_pose"):
        ax[6].plot(f, T[k], label=k)
    for a in ax:
        a.legend(loc="upper left", fontsize=8)
        for c in track["cuts"]:
            a.axvline(c, color="r", lw=0.6)
        a.grid(alpha=0.3)
    ax[-1].set_xticks(range(0, n + 1, 20))
    ax[-1].set_xlabel("frame (1-based); red lines: cuts")
    plt.tight_layout()
    (REPORT / "motion").mkdir(parents=True, exist_ok=True)
    plt.savefig(REPORT / "motion" / "curves.png", dpi=55)


if __name__ == "__main__":
    main()
