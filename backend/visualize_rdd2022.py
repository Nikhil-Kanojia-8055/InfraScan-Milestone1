
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw
import random

PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "datasets" / "RDD2022" / "India" / "India"
IMAGES = DATASET / "train" / "images"
XMLS = DATASET / "train" / "annotations" / "xmls"
OUTPUT = PROJECT / "datasets" / "eda_results" / "RDD2022" / "sample_bounding_boxes"

OUTPUT.mkdir(parents=True, exist_ok=True)

samples = []

for xml_file in XMLS.glob("*.xml"):
    try:
        root = ET.parse(xml_file).getroot()
    except ET.ParseError:
        continue

    if not root.findall("object"):
        continue

    filename = root.findtext("filename", xml_file.stem + ".jpg")
    image_path = IMAGES / filename

    if image_path.exists():
        samples.append((image_path, xml_file))

random.seed(42)
random.shuffle(samples)
samples = samples[:10]

for index, (image_path, xml_file) in enumerate(samples, start=1):
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        draw = ImageDraw.Draw(image)
        root = ET.parse(xml_file).getroot()

        for obj in root.findall("object"):
            label = obj.findtext("name", "UNKNOWN")
            box = obj.find("bndbox")

            if box is None:
                continue

            try:
                x1 = int(float(box.findtext("xmin")))
                y1 = int(float(box.findtext("ymin")))
                x2 = int(float(box.findtext("xmax")))
                y2 = int(float(box.findtext("ymax")))
            except (TypeError, ValueError):
                continue

            draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
            draw.text((x1, max(0, y1 - 15)), label, fill="red")

        image.save(OUTPUT / f"sample_{index:02d}.jpg")

print(f"Images visualized: {len(samples)}")
print(f"Saved to: {OUTPUT}")
