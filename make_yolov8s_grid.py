from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

SRC = Path("runs/comparison/visual_compare")
OUT = Path("runs/comparison/yolov8s_2x2.jpg")

picks = ["000003", "001943", "004662", "005572"]

crops = []
for sid in picks:
    img = Image.open(SRC / f"{sid}_compare.jpg")
    W, H = img.size
    third = W // 3
    mid = img.crop((third, 0, 2 * third, H))
    bbox = (0, 28, mid.width, mid.height)
    mid = mid.crop(bbox)
    crops.append((sid, mid))

target_w = min(c.width for _, c in crops)
target_h = min(c.height for _, c in crops)
resized = [(sid, c.resize((target_w, target_h), Image.LANCZOS)) for sid, c in crops]

label_h = 36
gap = 12
grid_w = target_w * 2 + gap
grid_h = (target_h + label_h) * 2 + gap

grid = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))
draw = ImageDraw.Draw(grid)

try:
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
except Exception:
    font = ImageFont.load_default()

positions = [
    (0, 0),
    (target_w + gap, 0),
    (0, target_h + label_h + gap),
    (target_w + gap, target_h + label_h + gap),
]

for (sid, img), (x, y) in zip(resized, positions):
    label = f"YOLOv8s  KITTI val #{sid}"
    draw.rectangle((x, y, x + target_w, y + label_h), fill=(30, 30, 30))
    tb = draw.textbbox((0, 0), label, font=font)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    draw.text((x + (target_w - tw) // 2, y + (label_h - th) // 2 - 2), label, fill=(255, 255, 255), font=font)
    grid.paste(img, (x, y + label_h))

grid.save(OUT, quality=92)
print(f"saved: {OUT}  size={grid.size}")
