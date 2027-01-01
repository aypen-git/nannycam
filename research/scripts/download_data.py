"""Download the selected Open Images files and the cry-audio samples.

Usage: python -I download_data.py <data_dir>
Sources: the public Open Images S3 bucket and the ESC-50 GitHub repository.
"""
import csv
import io
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

data = Path(sys.argv[1])


def fetch(url: str, dest: Path) -> int:
    if dest.exists() and dest.stat().st_size:
        return dest.stat().st_size
    with urllib.request.urlopen(url, timeout=60) as r:
        body = r.read()
    dest.write_bytes(body)
    return len(body)


oi = data / "openimages"
(oi / "images").mkdir(parents=True, exist_ok=True)
items = json.loads((oi / "selection.json").read_text())


def one(item):
    try:
        return fetch(f"https://open-images-dataset.s3.amazonaws.com/{item['split']}/{item['id']}.jpg",
                     oi / "images" / f"{item['id']}.jpg")
    except Exception as e:
        print("FAIL", item["id"], e)
        return 0


with ThreadPoolExecutor(16) as pool:
    sizes = list(pool.map(one, items))
print(f"openimages: {sum(map(bool, sizes))} images, {sum(sizes) / 1e6:.0f} MB")

# Per-image author and licence, required by CC BY.
wanted = {i["id"] for i in items}
rows = []
for name in ("test-images-with-rotation.csv", "validation-images-with-rotation.csv"):
    with open(data / "openimages_meta" / name, newline="") as f:
        rows += [r for r in csv.DictReader(f) if r["ImageID"] in wanted]
with open(oi / "attribution.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ImageID", "OriginalURL", "OriginalLandingURL", "License",
                                      "Author", "Title", "Rotation"], extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
print("licences:", sorted({r["License"] for r in rows}))

# ESC-10 subset (CC BY) crying-baby clips plus other ESC-10 sounds as non-cry.
esc = data / "esc10"
esc.mkdir(exist_ok=True)
base = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
meta_path = esc / "esc50.csv"
fetch(f"{base}/meta/esc50.csv", meta_path)
clips = [r for r in csv.DictReader(io.StringIO(meta_path.read_text())) if r["esc10"] == "True"]
with ThreadPoolExecutor(8) as pool:
    sizes = list(pool.map(lambda r: fetch(f"{base}/audio/{r['filename']}", esc / r["filename"]), clips))
print(f"esc10: {len(sizes)} clips, {sum(sizes) / 1e6:.0f} MB, "
      f"{sum(r['category'] == 'crying_baby' for r in clips)} crying_baby")
