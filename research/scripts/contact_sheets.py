"""Contact sheets with numbered person boxes, for hand-tagging age.

Usage: python -I contact_sheets.py <openimages_dir> <sheet_dir>
Also writes <sheet_dir>/index.json: sheet cell number -> image id.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

oi, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
items = json.loads((oi / "selection.json").read_text())
order = sorted(items, key=lambda i: (i["category"], i["id"]))
COLOURS = {"boy": "yellow", "girl": "yellow", "man": "cyan", "woman": "cyan", "person": "magenta"}
CELL, COLS, ROWS = 320, 6, 5
font = ImageFont.load_default(size=18)
for s in range(0, len(order), COLS * ROWS):
    sheet = Image.new("RGB", (CELL * COLS, CELL * ROWS), "black")
    for k, item in enumerate(order[s:s + COLS * ROWS]):
        im = Image.open(oi / "images" / f"{item['id']}.jpg").convert("RGB")
        im.thumbnail((CELL, CELL))
        d = ImageDraw.Draw(im)
        for n, b in enumerate(item["boxes"]):
            x0, y0, x1, y1 = b["box"]
            xy = [x0 * im.width, y0 * im.height, x1 * im.width, y1 * im.height]
            d.rectangle(xy, outline=COLOURS[b["label"]], width=2)
            d.text((xy[0] + 3, xy[1] + 2), str(n), fill=COLOURS[b["label"]], font=font,
                   stroke_width=2, stroke_fill="black")
        d.text((4, im.height - 24), f"#{s + k}", fill="white", font=font, stroke_width=3, stroke_fill="red")
        sheet.paste(im, ((k % COLS) * CELL, (k // COLS) * CELL))
    sheet.save(out / f"sheet_{s // (COLS * ROWS):03d}.jpg", quality=85)
(out / "index.json").write_text(json.dumps([i["id"] for i in order]))
for cat in dict.fromkeys(i["category"] for i in order):
    idx = [n for n, i in enumerate(order) if i["category"] == cat]
    print(cat, idx[0], idx[-1])
