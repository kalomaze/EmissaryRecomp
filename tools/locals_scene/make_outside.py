"""make_outside.py <gray_pier_4k.hdr> <tex/outside_hdri.png>: the view out of the room's window, from Poly Haven's
gray_pier HDRI (CC0): bare trees against an overcast sky, its 80th-percentile sky at 0.92, sRGB-encoded."""
import sys
import cv2
import numpy as np

a = cv2.imread(sys.argv[1], cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
h, w = a.shape[:2]
crop = a[int(h * 0.18):int(h * 0.50), int(w * 0.40):int(w * 0.90)]
img = np.clip(crop * (0.92 / np.percentile(crop.mean(axis=2), 80)), 0, 1)
srgb = np.where(img <= 0.0031308, img * 12.92, 1.055 * np.power(img, 1 / 2.4) - 0.055)
cv2.imwrite(sys.argv[2], (srgb * 255 + 0.5).astype(np.uint8))
