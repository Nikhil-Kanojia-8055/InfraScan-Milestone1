
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# InfraScan project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "RDD2022" / "India" / "India"
IMAGE_DIR = DATASET_DIR / "train" / "images"
ANNOTATION_DIR = DATASET_DIR / "train" / "annotations" / "xmls"
OUTPUT_DIR = PROJECT_DIR / "datasets" / "eda_results" / "RDD2022"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("InfraScan - RDD2022 Exploratory Data Analysis")
print("=" * 55)

# 1. Count images and XML annotation files
images = list(IMAGE_DIR.glob("*"))
xml_files = sorted(ANNOTATION_DIR.glob("*.xml"))

print(f"\nTraining images found: {len(images)}")
print(f"XML annotation files found: {len(xml_files)}")

image_names = {p.name for p in images}
class_counts = Counter()
images_with_objects = 0
empty_annotations = 0
invalid_boxes = 0
total_objects = 0
annotation_rows = []
missing_images = []

# 2. Read and validate XML annotations
for xml_file in xml_files:
    try:
        root = ET.parse(xml_file).getroot()
    except ET.ParseError:
        print(f"Warning: Invalid XML: {xml_file.name}")
        continue

    filename_node = root.find("filename")
    filename = (
        filename_node.text.strip()
        if filename_node is not None and filename_node.text
        else xml_file.stem + ".jpg"
    )

    if filename not in image_names:
        missing_images.append(filename)

    objects = root.findall("object")
    if not objects:
        empty_annotations += 1

    found_object = False

    for obj in objects:
        name_node = obj.find("name")
        class_name = (
            name_node.text.strip()
            if name_node is not None and name_node.text
            else "UNKNOWN"
        )

        box = obj.find("bndbox")
        if box is None:
            invalid_boxes += 1
            continue

        try:
            xmin = float(box.findtext("xmin", "nan"))
            ymin = float(box.findtext("ymin", "nan"))
            xmax = float(box.findtext("xmax", "nan"))
            ymax = float(box.findtext("ymax", "nan"))

            if not (xmin < xmax and ymin < ymax):
                invalid_boxes += 1
                continue
        except (TypeError, ValueError):
            invalid_boxes += 1
            continue

        class_counts[class_name] += 1
        total_objects += 1
        found_object = True

        annotation_rows.append({
            "image": filename,
            "class": class_name,
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "box_width": xmax - xmin,
            "box_height": ymax - ymin,
        })

    if found_object:
        images_with_objects += 1

# 3. Print summary
print(f"Images with valid labeled objects: {images_with_objects}")
print(f"XML files with no objects: {empty_annotations}")
print(f"Images referenced but not found: {len(missing_images)}")
print(f"Invalid or missing bounding boxes: {invalid_boxes}")
print(f"Total valid labeled objects: {total_objects}")

print("\nDamage class counts:")
for class_name, count in sorted(class_counts.items()):
    print(f"  {class_name}: {count}")

# 4. Save annotation-level CSV
csv_path = OUTPUT_DIR / "annotation_inventory.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    fields = [
        "image", "class", "xmin", "ymin", "xmax", "ymax",
        "box_width", "box_height"
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(annotation_rows)

# Save summary
summary_path = OUTPUT_DIR / "eda_summary.txt"
with summary_path.open("w", encoding="utf-8") as f:
    f.write("RDD2022 INDIA - EDA SUMMARY\n")
    f.write(f"Training images: {len(images)}\n")
    f.write(f"XML files: {len(xml_files)}\n")
    f.write(f"Images with valid labeled objects: {images_with_objects}\n")
    f.write(f"XML files with no objects: {empty_annotations}\n")
    f.write(f"Missing referenced images: {len(missing_images)}\n")
    f.write(f"Invalid bounding boxes: {invalid_boxes}\n")
    f.write(f"Total valid objects: {total_objects}\n\n")
    f.write("Damage class counts:\n")
    for class_name, count in sorted(class_counts.items()):
        f.write(f"{class_name}: {count}\n")

# 5. Graph: damage class distribution
if class_counts:
    names = sorted(class_counts)
    counts = [class_counts[n] for n in names]

    plt.figure(figsize=(9, 5))
    plt.bar(names, counts)
    plt.title("RDD2022 India - Damage Class Distribution")
    plt.xlabel("Damage class")
    plt.ylabel("Number of bounding boxes")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_damage_class_distribution.png", dpi=150)
    plt.close()

    # 6. Graph: bounding-box sizes
    widths = [row["box_width"] for row in annotation_rows]
    heights = [row["box_height"] for row in annotation_rows]

    plt.figure(figsize=(8, 5))
    plt.scatter(widths, heights, alpha=0.35)
    plt.title("RDD2022 India - Bounding Box Dimensions")
    plt.xlabel("Bounding box width (pixels)")
    plt.ylabel("Bounding box height (pixels)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_bounding_box_dimensions.png", dpi=150)
    plt.close()

# 7. Save missing image references, if any
if missing_images:
    with (OUTPUT_DIR / "missing_images.txt").open(
        "w", encoding="utf-8"
    ) as f:
        f.write("\n".join(sorted(set(missing_images))))

print(f"\nEDA files saved in:\n{OUTPUT_DIR}")
print("\nEDA completed.")
