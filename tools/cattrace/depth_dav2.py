"""Depth Anything V2 (Base) relative disparity for the three reference stills -> work/dav2_{name}.npy."""
import cv2
import numpy as np
from PIL import Image
from transformers import pipeline

from common import STILLS, WORK, ref


def main():
    p = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Base-hf", device="cpu")
    for n in STILLS:
        img = ref(n)
        d = p(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))["predicted_depth"].squeeze().numpy()
        np.save(WORK / f"dav2_{n}.npy", cv2.resize(d, img.shape[1::-1], interpolation=cv2.INTER_CUBIC))


if __name__ == "__main__":
    main()
