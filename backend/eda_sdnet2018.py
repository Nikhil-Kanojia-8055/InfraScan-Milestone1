from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, ImageStat
import matplotlib.pyplot as plt
import csv
import random
import hashlib
import time

# ---------- 1. Dataset and output paths ----------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "SDNET2018"
OUTPUT_DIR = PROJECT_DIR / "datasets" / "eda_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR}\n"
        "Check that SDNET2018 is extracted in the datasets folder."
    )

# ---------- 2. Scan and inspect images ----------
images = []
surface_counts = Counter()
class_counts = Counter()
surface_class_counts = defaultdict(Counter)
format_counts = Counter()
size_counts = Counter()
bad_images = []
pixel_hashes = {}
duplicate_images = []
start_time = time.time()

surface_names = {
    "D": "Bridge Deck",
    "P": "Pavement",
    "W": "Wall"
}

image_paths = sorted(
    path for path in DATASET_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
)

print("\n========== SDNET2018 EDA REPORT ==========")
print(f"Dataset folder: {DATASET_DIR}")
print(f"Image files found: {len(image_paths)}")
print("Scanning images. This may take several minutes...")

for index, path in enumerate(image_paths, start=1):
    relative_path = path.relative_to(DATASET_DIR)
    relative_parts = relative_path.parts

    # Expected structure: SDNET2018/D/CD/image.jpg
    if len(relative_parts) < 3:
        continue

    surface_folder = relative_parts[0].upper()
    label_folder = relative_parts[1].upper()

    if surface_folder not in surface_names:
        continue

    if label_folder.startswith("C"):
        label = "Cracked"
    elif label_folder.startswith("U"):
        label = "Uncracked"
    else:
        continue

    try:
        # Verify image can be opened
        with Image.open(path) as img:
            img.verify()

        # Reopen to read dimensions and calculate brightness/hash
        with Image.open(path) as img:
            width, height = img.size
            gray = img.convert("L")
            brightness = round(float(ImageStat.Stat(gray).mean[0]), 3)
            # Hash grayscale pixel bytes; exact grayscale pixel matches are duplicates
            pixel_hash = hashlib.sha256(
                width.to_bytes(4, "big")
                + height.to_bytes(4, "big")
                + gray.tobytes()
            ).hexdigest()

        file_size_bytes = path.stat().st_size
        file_relative = str(relative_path)

        duplicate_of = ""
        if pixel_hash in pixel_hashes:
            duplicate_of = pixel_hashes[pixel_hash]
            duplicate_images.append({
                "file": file_relative,
                "duplicate_of": duplicate_of,
                "pixel_hash": pixel_hash
            })
        else:
            pixel_hashes[pixel_hash] = file_relative

        row = {
            "file": file_relative,
            "surface": surface_names[surface_folder],
            "label": label,
            "format": path.suffix.lower(),
            "width": width,
            "height": height,
            "file_size_bytes": file_size_bytes,
            "brightness_mean_0_255": brightness,
            "pixel_hash": pixel_hash,
            "duplicate_of": duplicate_of
        }
        images.append(row)

        surface_counts[surface_names[surface_folder]] += 1
        class_counts[label] += 1
        surface_class_counts[surface_names[surface_folder]][label] += 1
        format_counts[path.suffix.lower()] += 1
        size_counts[f"{width}x{height}"] += 1

    except Exception as exc:
        bad_images.append({
            "file": str(relative_path),
            "error": str(exc)
        })

    if index % 5000 == 0 or index == len(image_paths):
        print(f"Processed {index}/{len(image_paths)} files")

if not images:
    raise RuntimeError(
        "No valid images were found in the expected D/CD, D/UD, "
        "P/CP, P/UP, W/CW, W/UW folder structure."
    )

# ---------- 3. Save detailed image inventory ----------
inventory_path = OUTPUT_DIR / "image_inventory.csv"
with inventory_path.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=images[0].keys())
    writer.writeheader()
    writer.writerows(images)

# ---------- 4. Save duplicate and unreadable reports ----------
duplicate_path = OUTPUT_DIR / "duplicate_images.csv"
with duplicate_path.open("w", newline="", encoding="utf-8-sig") as file:
    fields = ["file", "duplicate_of", "pixel_hash"]
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(duplicate_images)

bad_path = OUTPUT_DIR / "unreadable_images.csv"
with bad_path.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=["file", "error"])
    writer.writeheader()
    writer.writerows(bad_images)

# ---------- 5. Summary statistics ----------
total = len(images)
cracked = class_counts["Cracked"]
uncracked = class_counts["Uncracked"]
file_sizes_kb = [row["file_size_bytes"] / 1024 for row in images]
brightness_values = [row["brightness_mean_0_255"] for row in images]

print("\n========== EDA SUMMARY ==========")
print(f"Total valid images: {total}")
print(f"Cracked images: {cracked} ({cracked / total * 100:.2f}%)")
print(f"Uncracked images: {uncracked} ({uncracked / total * 100:.2f}%)")
print("\nImages by surface type:")
for surface, count in surface_counts.items():
    print(f"  {surface}: {count}")

print("\nImages by surface and class:")
for surface, counts in surface_class_counts.items():
    print(f"  {surface}: Cracked={counts['Cracked']}, Uncracked={counts['Uncracked']}")

print("\nImage formats:", dict(format_counts))
print("Most common image dimensions:", size_counts.most_common(10))
print(f"Unreadable/corrupted images: {len(bad_images)}")
print(f"Duplicate images found by grayscale pixel hash: {len(duplicate_images)}")
print(f"Average file size: {sum(file_sizes_kb) / len(file_sizes_kb):.2f} KB")
print(f"Minimum file size: {min(file_sizes_kb):.2f} KB")
print(f"Maximum file size: {max(file_sizes_kb):.2f} KB")
print(f"Average grayscale brightness (0-255): {sum(brightness_values) / len(brightness_values):.2f}")
print(f"Minimum mean brightness: {min(brightness_values):.2f}")
print(f"Maximum mean brightness: {max(brightness_values):.2f}")

# Save summary text
summary_path = OUTPUT_DIR / "eda_summary.txt"
with summary_path.open("w", encoding="utf-8") as file:
    file.write("SDNET2018 Exploratory Data Analysis Summary\n")
    file.write("=" * 45 + "\n")
    file.write(f"Total valid images: {total}\n")
    file.write(f"Cracked images: {cracked} ({cracked / total * 100:.2f}%)\n")
    file.write(f"Uncracked images: {uncracked} ({uncracked / total * 100:.2f}%)\n")
    file.write(f"Unreadable/corrupted images: {len(bad_images)}\n")
    file.write(f"Duplicate images by grayscale pixel hash: {len(duplicate_images)}\n")
    file.write(f"Average file size: {sum(file_sizes_kb) / len(file_sizes_kb):.2f} KB\n")
    file.write(f"Minimum file size: {min(file_sizes_kb):.2f} KB\n")
    file.write(f"Maximum file size: {max(file_sizes_kb):.2f} KB\n")
    file.write(f"Average grayscale brightness: {sum(brightness_values) / len(brightness_values):.2f}/255\n")
    file.write("\nImages by surface:\n")
    for surface, count in surface_counts.items():
        file.write(f"{surface}: {count}\n")
    file.write("\nImages by surface and class:\n")
    for surface, counts in surface_class_counts.items():
        file.write(f"{surface}: Cracked={counts['Cracked']}, Uncracked={counts['Uncracked']}\n")
    file.write(f"\nRuntime: {time.time() - start_time:.1f} seconds\n")

# ---------- 6. Graph: cracked vs uncracked ----------
plt.figure(figsize=(7, 5))
plt.bar(["Cracked", "Uncracked"], [cracked, uncracked])
plt.title("SDNET2018: Cracked vs Uncracked Images")
plt.ylabel("Number of images")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_class_distribution.png", dpi=200)
plt.close()

# ---------- 7. Graph: images by surface ----------
surfaces = list(surface_counts.keys())
counts = [surface_counts[s] for s in surfaces]
plt.figure(figsize=(8, 5))
plt.bar(surfaces, counts)
plt.title("SDNET2018: Images by Surface Type")
plt.ylabel("Number of images")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_surface_distribution.png", dpi=200)
plt.close()

# ---------- 8. Graph: cracked/uncracked by surface ----------
surfaces = list(surface_class_counts.keys())
cracked_values = [surface_class_counts[s]["Cracked"] for s in surfaces]
uncracked_values = [surface_class_counts[s]["Uncracked"] for s in surfaces]
positions = list(range(len(surfaces)))
bar_width = 0.35
plt.figure(figsize=(9, 5))
plt.bar([p - bar_width / 2 for p in positions], cracked_values, width=bar_width, label="Cracked")
plt.bar([p + bar_width / 2 for p in positions], uncracked_values, width=bar_width, label="Uncracked")
plt.xticks(positions, surfaces)
plt.ylabel("Number of images")
plt.title("Cracked vs Uncracked by Surface Type")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_surface_class_comparison.png", dpi=200)
plt.close()

# ---------- 9. Graph: image dimensions ----------
dimension_counts = Counter(f"{row['width']}x{row['height']}" for row in images)
top_dimensions = dimension_counts.most_common(10)
plt.figure(figsize=(10, 5))
plt.bar([item[0] for item in top_dimensions], [item[1] for item in top_dimensions])
plt.title("Most Common SDNET2018 Image Dimensions")
plt.ylabel("Number of images")
plt.xlabel("Width x Height (pixels)")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_image_dimensions.png", dpi=200)
plt.close()

# ---------- 10. Graph: sample image grid ----------
random.seed(42)
sample = random.sample(images, min(9, len(images)))
fig, axes = plt.subplots(3, 3, figsize=(10, 10))
for ax in axes.flat:
    ax.axis("off")
for ax, row in zip(axes.flat, sample):
    with Image.open(DATASET_DIR / row["file"]) as img:
        ax.imshow(img.convert("RGB"))
    ax.set_title(f"{row['surface']} - {row['label']}", fontsize=9)
    ax.axis("off")
fig.suptitle("Sample Images from SDNET2018", fontsize=14)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "05_sample_images.png", dpi=200)
plt.close(fig)

# ---------- 11. Graph: file-size distribution ----------
plt.figure(figsize=(9, 5))
plt.hist(file_sizes_kb, bins=40, edgecolor="black")
plt.title("SDNET2018 Image File-Size Distribution")
plt.xlabel("File size (KB)")
plt.ylabel("Number of images")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "06_file_size_distribution.png", dpi=200)
plt.close()

# ---------- 12. Graph: brightness distribution ----------
plt.figure(figsize=(9, 5))
plt.hist(brightness_values, bins=40, edgecolor="black")
plt.title("SDNET2018 Grayscale Brightness Distribution")
plt.xlabel("Mean grayscale brightness (0=black, 255=white)")
plt.ylabel("Number of images")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "07_brightness_distribution.png", dpi=200)
plt.close()

print("\nEDA completed successfully!")
print(f"Valid images analyzed: {total}")
print(f"Reports and graphs saved in: {OUTPUT_DIR}")
print(f"Runtime: {time.time() - start_time:.1f} seconds")
print("==========================================")
