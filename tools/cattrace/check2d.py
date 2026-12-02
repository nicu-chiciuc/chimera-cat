"""Draw work/trace2d.json over the front close-up pasted on the registered wide shot (work/trace2d.png)."""
import cv2
import numpy as np

from common import WORK, load_json, ref
from vec import draw

C = dict(outline=(255, 255, 255), eyes=(255, 200, 120), highlights=(255, 255, 255), nose=(150, 150, 255), mouth=(120, 120, 255), muzzle=(255, 120, 255),
         markings=(90, 170, 230), whiskers=(200, 255, 200), ears=(0, 160, 255), body=(180, 180, 180), paws=(180, 220, 180))
PAD = np.array([350, 100])
SIZE = (2150, 1660)  # h, w


def backdrop(meta):
    s, t = meta["wide"]["scale"], np.array(meta["wide"]["shift"])
    M = np.float32([[s, 0, t[0] + PAD[0]], [0, s, t[1] + PAD[1]]])
    bg = cv2.warpAffine(ref("wide"), M, SIZE[::-1], borderValue=(255, 255, 255))
    bg[PAD[1]:PAD[1] + 960, PAD[0]:PAD[0] + 960] = ref("front")
    return bg


def main():
    d = load_json(WORK / "trace2d.json")
    bg = backdrop(d["meta"])
    o, k = (bg * 0.5).astype(np.uint8), np.zeros_like(bg)
    for n, ls in d["groups"].items():
        L = [np.array(p) + PAD for p in ls]
        o = np.maximum(o, draw(L, SIZE, color=(0, 255, 255), width=2))
        k = np.maximum(k, draw(L, SIZE, color=C.get(n, (200, 200, 200)), width=2))
    cv2.imwrite(str(WORK / "trace2d.png"), cv2.resize(np.hstack([o, k]), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main()
