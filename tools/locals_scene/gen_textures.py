"""Textures for the Locals scene: the view out of the window, the can's label, a bracket sheet, vent slots."""
import math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
random.seed(7); np.random.seed(7)
OUT = "tex/"

# --- outside: an overcast winter sky, a building's pale facade low on the right, bare trees in front --------------
W, H = 4096, 1536
img = Image.new("RGB", (W, H))
sky = np.zeros((H, W, 3), np.float32)
y = np.linspace(0, 1, H)[:, None]
sky[..., 0] = 0.93 - 0.05 * y; sky[..., 1] = 0.95 - 0.05 * y; sky[..., 2] = 0.98 - 0.04 * y
noise = np.asarray(Image.fromarray((np.random.rand(H // 64, W // 64) * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)) / 255.0
sky += (noise[..., None] - 0.5) * 0.04
img = Image.fromarray((np.clip(sky, 0, 1) * 255).astype(np.uint8))
d = ImageDraw.Draw(img)
# a far building low on the right, pale and hazy
d.rectangle([int(W * 0.72), int(H * 0.62), W, H], fill=(214, 214, 212))
for k in range(8):
    x0 = int(W * 0.74) + k * 130
    d.rectangle([x0, int(H * 0.68), x0 + 70, int(H * 0.76)], fill=(190, 192, 194))
def branch(x, y, ang, length, width, depth):
    if depth == 0 or length < 6:
        return
    x2 = x + length * math.cos(ang); y2 = y - length * math.sin(ang)
    shade = int(70 + (6 - min(depth, 6)) * 18)
    d.line([(x, y), (x2, y2)], fill=(shade, shade - 2, shade - 4), width=max(1, int(width)))
    n = random.choice((2, 2, 3))
    for i in range(n):
        branch(x2, y2, ang + random.uniform(-0.75, 0.75), length * random.uniform(0.62, 0.8), width * 0.68, depth - 1)
for tx, base_ang, size in ((300, 1.25, 330), (1400, 1.45, 300), (2550, 1.7, 360), (3500, 1.4, 280), (900, 1.6, 240)):
    branch(tx, H + 40, base_ang, size, 26, 9)
img = img.filter(ImageFilter.GaussianBlur(5))
img.save(OUT + "outside.png")

# --- the can's label: orange and yellow fruit all over, a red band at the top (no brand) -------------------------
W, H = 1024, 512
lab = Image.new("RGB", (W, H), (226, 120, 20))
d = ImageDraw.Draw(lab)
for yy in range(H):
    t = yy / H
    d.line([(0, yy), (W, yy)], fill=(int(232 - 30 * t), int(132 - 50 * t), int(24 - 8 * t)))
for i in range(90):
    cx, cy, r = random.randint(-30, W + 30), random.randint(70, H + 20), random.randint(16, 48)
    col = random.choice([(250, 180, 30), (245, 205, 70), (215, 85, 18), (238, 140, 25), (180, 60, 15), (110, 140, 35)])
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    d.ellipse([cx - r * 0.5, cy - r * 0.65, cx - r * 0.05, cy - r * 0.2], fill=tuple(min(255, c + 45) for c in col))
d.rectangle([0, 0, W, 58], fill=(196, 28, 30)); d.rectangle([0, 58, W, 66], fill=(240, 232, 220))
lab = lab.filter(ImageFilter.GaussianBlur(1.5))
lab.save(OUT + "can_label.png")

# --- a bracket sheet: printed bracket lines, names scrawled as pen strokes (illegible), folded --------------------
W, H = 1240, 1754
pap = Image.new("RGB", (W, H), (244, 243, 238))
d = ImageDraw.Draw(pap)
rows = 16
for r in range(rows):
    y0 = 180 + r * 92
    d.line([(90, y0), (380, y0)], fill=(60, 60, 64), width=3)
    if r % 2 == 0:
        d.line([(380, y0), (380, y0 + 92)], fill=(60, 60, 64), width=3)
        d.line([(380, y0 + 46), (640, y0 + 46)], fill=(60, 60, 64), width=3)
    if r % 4 == 0:
        d.line([(640, y0 + 46), (640, y0 + 230)], fill=(60, 60, 64), width=3)
        d.line([(640, y0 + 138), (900, y0 + 138)], fill=(60, 60, 64), width=3)
    # pen scrawl above the line
    x = 100 + random.randint(0, 20)
    pts = [(x + i * 9, y0 - 12 - 10 * math.sin(i * 1.7 + r) * random.uniform(0.5, 1.2)) for i in range(random.randint(14, 26))]
    d.line(pts, fill=(25, 40, 120), width=3)
d.line([(80, 100), (700, 100)], fill=(40, 40, 40), width=6)
pap = pap.filter(ImageFilter.GaussianBlur(0.8))
pap.save(OUT + "bracket.png")

# --- vent slots for the TV's side panel (white = slot) ---------------------------------------------------------
W, H = 512, 1024
v = Image.new("L", (W, H), 0)
d = ImageDraw.Draw(v)
for c in range(4):
    for r in range(22):
        x0 = 60 + c * 105; y0 = 70 + r * 40
        d.rounded_rectangle([x0, y0, x0 + 80, y0 + 16], 8, fill=255)
v = v.filter(ImageFilter.GaussianBlur(1.5))
v.save(OUT + "vents.png")
print("textures written")
