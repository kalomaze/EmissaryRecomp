"""Packs the Blender passes into the recomp's Locals assets.
locals_room.jpg  the room (sRGB), JPEG quality 95, 4:4:4 (the render is denoised: a seventh of a PNG's size, the
                 difference under 1 level in 255 on average).
locals_cover.png grey 8-bit, the room's size: the glass's coverage (the recomp makes it the room's alpha).
locals_light.jpg the light the screen throws on the room (white screen), half size, JPEG quality 92.
locals_glass.png RGBA 8-bit, half size: the glass's own UVs per pixel, u = R*256+G, v = B*256+A over 65535
                 (v up), spread a few pixels past the glass so filtered lookups at its edge stay valid."""
import cv2, numpy as np
from PIL import Image
OUT = "E:/brawl-online-testing/locals/assets/"
base = np.asarray(Image.open("E:/brawl-online-testing/locals/scene/out/base.png").convert("RGB"))
uvp = cv2.imread("E:/brawl-online-testing/locals/scene/out/uv.png", cv2.IMREAD_UNCHANGED)
alpha = uvp[..., 3].astype(np.float64) / 65535.0
exposure = 1.0          # the uv pass renders at exposure 0
u = uvp[..., 2] / 65535.0 / exposure
v = uvp[..., 1] / 65535.0 / exposure
Image.fromarray(base, "RGB").save(OUT + "locals_room.jpg", quality=95, subsampling=0, optimize=True)
Image.fromarray(np.round(alpha * 255).astype(np.uint8), "L").save(OUT + "locals_cover.png", optimize=True)
light = Image.open("E:/brawl-online-testing/locals/scene/out/screenlight.png").convert("RGB")
light.save(OUT + "locals_light.jpg", quality=92, subsampling=0, optimize=True)
# half-size UVs: average the covered pixels only, then grow outward
h, w = alpha.shape
def half(a):
    return a.reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3))
cov = (alpha > 0.99).astype(np.float64)
cw = half(cov)
uh = half(u * cov) / np.maximum(cw, 1e-9)
vh = half(v * cov) / np.maximum(cw, 1e-9)
valid = cw > 0
for _ in range(12):
    nb_u = np.zeros_like(uh); nb_v = np.zeros_like(vh); nb_n = np.zeros_like(uh)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        m = np.roll(np.roll(valid, dy, 0), dx, 1)
        nb_u += np.roll(np.roll(uh * valid, dy, 0), dx, 1); nb_v += np.roll(np.roll(vh * valid, dy, 0), dx, 1); nb_n += m
    grow = (~valid) & (nb_n > 0)
    uh[grow] = nb_u[grow] / nb_n[grow]; vh[grow] = nb_v[grow] / nb_n[grow]
    valid = valid | grow
uq = np.clip(np.round(uh * 65535), 0, 65535).astype(np.uint32) * valid
vq = np.clip(np.round(vh * 65535), 0, 65535).astype(np.uint32) * valid
glass = np.dstack([uq >> 8, uq & 255, vq >> 8, vq & 255]).astype(np.uint8)
Image.fromarray(glass, "RGBA").save(OUT + "locals_glass.png", optimize=True)
m = alpha > 0.99
print("visible u", u[m].min(), u[m].max(), "v", v[m].min(), v[m].max())
