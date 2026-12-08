
from pathlib import Path
from collections import Counter
from scipy.io import loadmat
from PIL import Image
import matplotlib.pyplot as plt
import csv
import time

# ---------- 1. Paths ----------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "CFD"
IMAGE_DIR = DATASET_DIR / "image"
GT_DIR = DATASET_DIR / "groundTruth"
SEG_DIR = DATASET_DIR / "seg"
OUTPUT_DIR = PROJECT_DIR / "datasets" / "eda_results" / "CFD"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

start_time = time.time()

if not IMAGE_DIR.exists() or not GT_DIR.exists() or not SEG_DIR.exists():
    raise FileNotFoundError(
        f"Expected image, groundTruth, and seg folders inside {DATASET_DIR}"
    )

# ---------- 2. Inventory and inspect images ----------
image_files = sorted(
    p for p in IMAGE_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
)
gt_files = {p.stem: p for p in GT_DIR.glob("*.mat")}
seg_files = {p.stem: p for p in SEG_DIR.glob("*.seg")}

inventory = []
width_counts = Counter()
height_counts = Counter()
format_counts = Counter()
bad_images = []
matched_count = 0

for path in image_files:
    try:
        with Image.open(path) as img:
            width, height = img.size
            img_format = img.format or path.suffix.lstrip(".").upper()
            img.verify()

        has_gt = path.stem in gt_files
        has_seg = path.stem in seg_files
        matched_count += int(has_gt and has_seg)

        width_counts[width] += 1
        height_counts[height] += 1
        format_counts[img_format] += 1

        inventory.append({
            "filename": path.name,
            "width": width,
            "height": height,
            "format": img_format,
            "size_kb": round(path.stat().st_size / 1024, 2),
            "has_ground_truth_mat": has_gt,
            "has_seg_file": has_seg,
        })
    except Exception as exc:
        bad_images.append({"filename": path.name, "error": str(exc)})

# ---------- 3. Image inventory CSV ----------
inventory_path = OUTPUT_DIR / "01_image_inventory.csv"
with inventory_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "filename", "width", "height", "format", "size_kb",
        "has_ground_truth_mat", "has_seg_file"
    ])
    writer.writeheader()
    writer.writerows(inventory)

# ---------- 4. Annotation and image summary ----------
summary = {
    "image_files_found": len(image_files),
    "valid_images": len(inventory),
    "unreadable_images": len(bad_images),
    "ground_truth_mat_files": len(gt_files),
    "seg_files": len(seg_files),
    "images_with_both_annotations": matched_count,
    "images_without_both_annotations": len(inventory) - matched_count,
}

with (OUTPUT_DIR / "02_dataset_summary.txt").open("w", encoding="utf-8") as f:
    f.write("CrackForest Dataset EDA Summary\n")
    f.write("=" * 36 + "\n")
    for key, value in summary.items():
        f.write(f"{key}: {value}\n")

with (OUTPUT_DIR / "03_unreadable_images.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=["filename", "error"])
    writer.writeheader()
    writer.writerows(bad_images)

# ---------- 5. Image dimensions graph ----------
if inventory:
    labels = [row["filename"] for row in inventory]
    widths = [row["width"] for row in inventory]
    heights = [row["height"] for row in inventory]
    sizes = [row["size_kb"] for row in inventory]

    plt.figure(figsize=(8, 5))
    plt.scatter(widths, heights, alpha=0.7)
    plt.title("CFD Image Dimensions")
    plt.xlabel("Width (pixels)")
    plt.ylabel("Height (pixels)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_image_dimensions.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(sizes, bins=25, edgecolor="black")
    plt.title("CFD Image File-Size Distribution")
    plt.xlabel("File size (KB)")
    plt.ylabel("Number of images")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_file_size_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(["Matched", "Missing annotation"],
            [matched_count, len(inventory) - matched_count])
    plt.title("CFD Image Annotation Availability")
    plt.ylabel("Number of images")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_annotation_availability.png", dpi=160)
    plt.close()

# ---------- 6. Inspect MATLAB segmentation and boundaries ----------
# ---------- 6. Inspect MATLAB segmentation and boundaries ----------
import numpy as np

mask_rows = []

for stem in sorted(set(gt_files) & set(seg_files)):
    mat_path = gt_files[stem]

    try:
        data = loadmat(
            mat_path,
            squeeze_me=True,
            struct_as_record=False
        )
        ground_truth = data["groundTruth"]

        for field in ("Segmentation", "Boundaries"):
            arr = np.asarray(getattr(ground_truth, field))

            if arr.ndim != 2:
                raise ValueError(
                    f"{field} has unexpected shape: {arr.shape}"
                )

            values, counts = np.unique(arr, return_counts=True)

            for value, count in zip(values, counts):
                mask_rows.append({
                    "filename": mat_path.name,
                    "field": field,
                    "height": arr.shape[0],
                    "width": arr.shape[1],
                    "value": int(value),
                    "pixel_count": int(count),
                })

    except Exception as exc:
        mask_rows.append({
            "filename": mat_path.name,
            "field": "ERROR",
            "height": "",
            "width": "",
            "value": "",
            "pixel_count": str(exc),
        })