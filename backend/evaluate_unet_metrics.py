
from pathlib import Path
import csv
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

PRED_DIR = ROOT / "datasets" / "CFD" / "mask_preview"
GT_DIR = ROOT / "datasets" / "CFD" / "masks"
OUT_DIR = ROOT / "datasets" / "CFD" / "evaluation_results"

THRESHOLD = 127
OUT_DIR.mkdir(parents=True, exist_ok=True)

results = []

def safe_divide(a, b):
    return float(a / b) if b else 0.0

for pred_file in sorted(PRED_DIR.glob("*_unet_prediction.png")):

    image_id = pred_file.name.replace("_unet_prediction.png", "")
    gt_file = GT_DIR / f"{image_id}.png"

    if not gt_file.exists():
        print(f"Skipping {image_id}: ground truth missing")
        continue

    pred_img = cv2.imread(str(pred_file), cv2.IMREAD_GRAYSCALE)
    gt_img = cv2.imread(str(gt_file), cv2.IMREAD_GRAYSCALE)

    if pred_img is None or gt_img is None:
        print(f"Skipping {image_id}: unable to read masks")
        continue

    if pred_img.shape != gt_img.shape:
        print(f"Skipping {image_id}: dimensions do not match")
        continue

    pred = pred_img > THRESHOLD
    gt = gt_img > THRESHOLD

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())

    dice = safe_divide(2 * tp, 2 * tp + fp + fn)
    iou = safe_divide(tp, tp + fp + fn)
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)
    accuracy = safe_divide(tp + tn, tp + tn + fp + fn)

    row = {
        "image_id": image_id,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "pixel_accuracy": accuracy
    }

    results.append(row)

    print(f"\nImage: {image_id}")
    for key in [
        "dice", "iou", "precision",
        "recall", "specificity", "pixel_accuracy"
    ]:
        print(f"{key}: {row[key]:.4f}")

if not results:
    raise SystemExit("No valid prediction and ground-truth pairs found.")

csv_path = OUT_DIR / "unet_segmentation_metrics.csv"
json_path = OUT_DIR / "unet_segmentation_metrics.json"

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

metric_names = [
    "dice", "iou", "precision",
    "recall", "specificity", "pixel_accuracy"
]

report = {
    "images_evaluated": len(results),
    "threshold": 0.5,
    "mean_metrics": {
        metric: float(np.mean([r[metric] for r in results]))
        for metric in metric_names
    },
    "per_image_results": results,
    "note": "Metrics apply only to matched predicted masks."
}

json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\nEvaluation completed successfully.")
print("Images evaluated:", len(results))
print("CSV:", csv_path)
print("JSON:", json_path)
