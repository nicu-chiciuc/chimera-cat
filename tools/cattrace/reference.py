"""Extract frames and build cleaner reference stills: upscale each frame of a still stretch,
align it to the centre frame (ECC, affine) and take the per-pixel median."""
import subprocess

import cv2
import numpy as np

from common import FRAMES, REPORT, STILLS, UP, VIDEO, WORK, frame


def extract():
    FRAMES.mkdir(parents=True, exist_ok=True)
    if not (FRAMES / "f0001.png").exists():
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(VIDEO), str(FRAMES / "f%04d.png")], check=True)


def up(img):
    return cv2.resize(img, None, fx=UP, fy=UP, interpolation=cv2.INTER_LANCZOS4)


def build(name, centre, a, b):
    base = up(frame(centre))
    g0 = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32)
    stack, kept = [base.astype(np.float32)], [centre]
    for i in range(a, b + 1):
        if i == centre:
            continue
        img = up(frame(i))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(g0, g, warp, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
        except cv2.error:
            continue
        if cc < 0.97:
            continue
        al = cv2.warpAffine(img, warp, (base.shape[1], base.shape[0]), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        stack.append(al.astype(np.float32))
        kept.append(i)
    med = np.median(np.stack(stack), axis=0)
    # mild unsharp mask: the median softens what the codec already blurred
    blur = cv2.GaussianBlur(med, (0, 0), 2.0)
    out = np.clip(med + 0.6 * (med - blur), 0, 255).astype(np.uint8)
    cv2.imwrite(str(WORK / f"ref_{name}.png"), out)
    print(name, "frames used:", kept)
    return out


def main():
    extract()
    WORK.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    refs = {n: build(n, *v) for n, v in STILLS.items()}
    tiles = []
    for n, (c, _, _) in STILLS.items():
        raw = cv2.resize(frame(c), (480, 480), interpolation=cv2.INTER_NEAREST)
        tiles.append(np.hstack([raw, cv2.resize(refs[n], (480, 480), interpolation=cv2.INTER_AREA)]))
    sheet = np.vstack(tiles)
    for k, (n, (c, _, _)) in enumerate(STILLS.items()):
        cv2.putText(sheet, f"{n}: frame {c} ({(c - 1) / 30:.2f} s) raw | aligned median", (8, 24 + 480 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
    cv2.imwrite(str(REPORT / "frames.png"), sheet)


if __name__ == "__main__":
    main()
