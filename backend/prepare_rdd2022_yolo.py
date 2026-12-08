
from pathlib import Path
import xml.etree.ElementTree as ET
import random
import os
import shutil
import yaml

PROJECT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT / "datasets" / "RDD2022" / "India" / "India"
IMAGE_DIR = SOURCE / "train" / "images"
XML_DIR = SOURCE / "train" / "annotations" / "xmls"
OUTPUT = PROJECT / "datasets" / "RDD2022" / "yolo_dataset"

# Exclude the single suspicious D0w0 annotation.
EXCLUDED_CLASSES = {"D0w0"}
SEED = 42
VAL_RATIO = 0.20

records = []
class_names = set()
missing_images = 0
invalid_boxes = 0
excluded_objects = 0

for xml_file in sorted(XML_DIR.glob("*.xml")):
    try:
        root = ET.parse(xml_file).getroot()
    except ET.ParseError:
        continue

    filename = root.findtext("filename", xml_file.stem + ".jpg")
    image_path = IMAGE_DIR / Path(filename).name

    if not image_path.exists():
        # Try common extensions using the XML filename stem.
        image_path = next(
            (IMAGE_DIR / f"{xml_file.stem}{ext}"
             for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG")
             if (IMAGE_DIR / f"{xml_file.stem}{ext}").exists()),
            None
        )

    if image_path is None:
        missing_images += 1
        continue

    try:
        from PIL import Image
        with Image.open(image_path) as image:
            width, height = image.size
    except Exception:
        continue

    labels = []

    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()

        if not name or name in EXCLUDED_CLASSES:
            excluded_objects += 1
            continue

        box = obj.find("bndbox")
        if box is None:
            invalid_boxes += 1
            continue

        try:
            x1 = float(box.findtext("xmin"))
            y1 = float(box.findtext("ymin"))
            x2 = float(box.findtext("xmax"))
            y2 = float(box.findtext("ymax"))
        except (TypeError, ValueError):
            invalid_boxes += 1
            continue

        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            invalid_boxes += 1
            continue

        class_names.add(name)
        labels.append((name, x1, y1, x2, y2))

    # Only use images with at least one valid annotated object.
    if labels:
        records.append({
            "image": image_path,
            "labels": labels,
            "width": width,
            "height": height,
        })

class_names = sorted(class_names)
class_to_id = {name: idx for idx, name in enumerate(class_names)}

if len(records) < 2 or not class_names:
    raise RuntimeError("Not enough valid labeled images/classes to split.")

random.Random(SEED).shuffle(records)
val_count = max(1, round(len(records) * VAL_RATIO))
val_records = records[:val_count]
train_records = records[val_count:]

for split in ("train", "val"):
    (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)

def place_image(source, destination):
    if destination.exists():
        destination.unlink()
    try:
        # Saves disk space when source and destination are on the same drive.
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)

def write_split(items, split):
    for item in items:
        source_image = item["image"]
        destination_image = OUTPUT / "images" / split / source_image.name
        label_file = OUTPUT / "labels" / split / f"{source_image.stem}.txt"

        place_image(source_image, destination_image)

        width = item["width"]
        height = item["height"]
        lines = []

        for name, x1, y1, x2, y2 in item["labels"]:
            class_id = class_to_id[name]
            x_center = ((x1 + x2) / 2) / width
            y_center = ((y1 + y2) / 2) / height
            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height

            lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} "
                f"{box_width:.6f} {box_height:.6f}"
            )

        label_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

write_split(train_records, "train")
write_split(val_records, "val")

config = {
    "path": OUTPUT.resolve().as_posix(),
    "train": "images/train",
    "val": "images/val",
    "names": class_to_id,
}

with (OUTPUT / "data.yaml").open("w", encoding="utf-8") as file:
    yaml.safe_dump(config, file, sort_keys=False)

print("\nRDD2022 YOLO preparation completed!")
print(f"Training images: {len(train_records)}")
print(f"Validation images: {len(val_records)}")
print(f"Classes: {class_to_id}")
print(f"Excluded suspicious objects: {excluded_objects}")
print(f"Invalid boxes skipped: {invalid_boxes}")
print(f"Missing images: {missing_images}")
print(f"Dataset config: {OUTPUT / 'data.yaml'}")
