"""Paints the maker's marks out of the bought CRT model's texture maps (TRINITRON on the bezel, SONY under the
screen): each mark's box is inpainted from round it in every map. (SONY is also raised geometry: scene.py deletes it.)
python -I debrand.py <textures dir> <out dir>"""
import sys, os
import cv2
import numpy as np

SRC, DST = sys.argv[1], sys.argv[2]
BOXES = [(2074, 2528, 2112, 2648), (2880, 2092, 2922, 2228)]  # x0, y0, x1, y1 in the 4096 atlas
maps = {k: cv2.imread(os.path.join(SRC, f"crt_tv_{k}.png"), cv2.IMREAD_UNCHANGED)
        for k in ("BaseColor", "Normal", "Roughness", "Metallic", "Height", "Emissive")}
mask = np.zeros(maps["BaseColor"].shape[:2], np.uint8)
for x0, y0, x1, y1 in BOXES:  # the marks fill their boxes: the whole box is filled in from round it
    mask[y0:y1, x0:x1] = 255
cv2.imwrite(os.path.join(DST, "debrand_mask.png"), mask)
for k, img in maps.items():
    out = img.copy()
    for x0, y0, x1, y1 in BOXES:
        pad = 24
        X0, Y0, X1, Y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        m = mask[Y0:Y1, X0:X1]
        tile = img[Y0:Y1, X0:X1]
        t8 = tile if tile.dtype == np.uint8 else (tile / 257.0).round().astype(np.uint8)
        chans = [t8] if t8.ndim == 2 else [np.ascontiguousarray(t8[..., c]) for c in range(t8.shape[2])]
        r = [cv2.inpaint(c, m, 9, cv2.INPAINT_TELEA) for c in chans]
        r = r[0] if t8.ndim == 2 else np.stack(r, -1)
        if tile.dtype != np.uint8:  # inpaint works on 8 bits: keep the untouched pixels exact
            r = r.astype(np.uint16) * 257
        r = np.where((m > 0)[..., None] if tile.ndim == 3 else (m > 0), r, tile)
        out[Y0:Y1, X0:X1] = r
    cv2.imwrite(os.path.join(DST, f"crt_tv_{k}.png"), out)
    print(k, img.dtype, img.shape, "masked px", int((mask > 0).sum()))
