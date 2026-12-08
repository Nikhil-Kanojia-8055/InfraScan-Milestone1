"""
InfraScan - Crack Geometry Extraction (mask-based, pixel units only)
Reads *_unet_prediction.png masks from datasets/CFD/mask_preview/
Writes CSV and JSON into datasets/CFD/geometry_results/
All measurements are image pixels, NOT millimetres or engineering severity.
"""
from pathlib import Path
import csv
import json
import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
MASK_DIR = PROJECT_DIR / "datasets" / "CFD" / "mask_preview"
OUTPUT_DIR = PROJECT_DIR / "datasets" / "CFD" / "geometry_results"
THRESHOLD = 127

def skeleton_length_pixels(binary_mask):
    image = (binary_mask > 0).astype(np.uint8) * 255
    skeleton = np.zeros_like(image)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(max(image.shape)):
        if cv2.countNonZero(image) == 0:
            break
        eroded = cv2.erode(image, element)
        opened = cv2.dilate(eroded, element)
        edge = cv2.subtract(image, opened)
        skeleton = cv2.bitwise_or(skeleton, edge)
        image = eroded
    return int(cv2.countNonZero(skeleton))

def analyze_mask(mask_path):
    gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not read mask: {mask_path}")
    binary = (gray >= THRESHOLD).astype(np.uint8)
    height, width = binary.shape
    crack_pixels = int(binary.sum())
    contours, _ = cv2.findContours(
        binary.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    components = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        x, y, box_w, box_h = cv2.boundingRect(contour)
        components.append({
            "area_px2": round(area, 2),
            "perimeter_px": round(perimeter, 2),
            "bbox_x_px": int(x),
            "bbox_y_px": int(y),
            "bbox_width_px": int(box_w),
            "bbox_height_px": int(box_h),
        })
    return {
        "filename": mask_path.name,
        "image_width_px": int(width),
        "image_height_px": int(height),
        "crack_pixel_count": crack_pixels,
        "crack_pixel_fraction": round(crack_pixels / (width * height), 6),
        "component_count": len(contours),
        "total_contour_area_px2": round(sum(c["area_px2"] for c in components), 2),
        "total_contour_perimeter_px": round(sum(c["perimeter_px"] for c in components), 2),
        "skeleton_length_px_approx": skeleton_length_pixels(binary),
        "components": components,
        "units_note": "Image-pixel measurements only; not physical dimensions.",
    }

def main():
    if not MASK_DIR.exists():
        raise FileNotFoundError(f"Mask folder not found: {MASK_DIR}")
    mask_files = sorted(MASK_DIR.glob("*_unet_prediction.png"))
    if not mask_files:
        raise FileNotFoundError(f"No *_unet_prediction.png masks found in {MASK_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for mask_path in mask_files:
        try:
            item = analyze_mask(mask_path)
            results.append(item)
            print(
                f"{mask_path.name}: components={item['component_count']}, "
                f"crack_pixels={item['crack_pixel_count']}, "
                f"skeleton_length~={item['skeleton_length_px_approx']} px"
            )
        except Exception as exc:
            print(f"SKIPPED {mask_path.name}: {exc}")
    if not results:
        raise RuntimeError("No masks could be analyzed.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "crack_geometry.json"
    csv_path = OUTPUT_DIR / "crack_geometry.csv"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    fields = [
        "filename", "image_width_px", "image_height_px", "crack_pixel_count",
        "crack_pixel_fraction", "component_count", "total_contour_area_px2",
        "total_contour_perimeter_px", "skeleton_length_px_approx", "units_note",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for item in results:
            writer.writerow({key: item[key] for key in fields})
    print("\nGeometry extraction complete.")
    print(f"Masks analyzed: {len(results)}")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print("Reminder: these pixel measurements are not real-world crack width/length.")

if __name__ == "__main__":
    main()
