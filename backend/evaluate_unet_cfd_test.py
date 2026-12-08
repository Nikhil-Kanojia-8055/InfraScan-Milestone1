import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_unet_cfd import CrackDataset, SmallUNet

MANIFEST_PATH = ROOT / "datasets" / "CFD" / "split_manifest_seed42.json"
CHECKPOINT_PATH = ROOT / "backend" / "models" / "cfd_unet_split42_best.pth"
OUTPUT_DIR = ROOT / "datasets" / "CFD" / "test_evaluation"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

THRESHOLD = 0.5
EPS = 1e-8


def calculate_metrics(tp, fp, fn, tn):
    return {
        "dice": (2 * tp) / (2 * tp + fp + fn + EPS),
        "iou": tp / (tp + fp + fn + EPS),
        "precision": tp / (tp + fp + EPS),
        "recall": tp / (tp + fn + EPS),
        "specificity": tn / (tn + fp + EPS),
        "pixel_accuracy": (tp + tn) / (tp + fp + fn + tn + EPS)
    }


def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    test_ids = manifest["test"]

    if len(test_ids) != 18 or len(set(test_ids)) != 18:
        raise RuntimeError("Expected exactly 18 unique test IDs.")

    dataset = CrackDataset()
    dataset_ids = [
        Path(image_path).stem for image_path, _ in dataset.pairs
    ]

    if len(dataset_ids) != len(set(dataset_ids)):
        raise RuntimeError("Duplicate image IDs found in dataset.")

    index_by_id = {image_id: i for i, image_id in enumerate(dataset_ids)}

    missing = [image_id for image_id in test_ids if image_id not in index_by_id]
    if missing:
        raise RuntimeError(f"Test images missing from dataset: {missing}")

    test_indices = [index_by_id[image_id] for image_id in test_ids]
    test_dataset = Subset(dataset, test_indices)
    loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    device = torch.device("cpu")
    torch.set_num_threads(3)

    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location=device, weights_only=False
    )

    if checkpoint.get("threshold") != THRESHOLD:
        raise RuntimeError("Checkpoint threshold does not match evaluation threshold.")

    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    total_tp = total_fp = total_fn = total_tn = 0
    image_results = []

    with torch.no_grad():
        for position, (images, masks) in enumerate(loader):
            image_id = test_ids[position]
            images = images.to(device)
            masks = masks.to(device)

            probabilities = torch.sigmoid(model(images))
            predictions = probabilities > THRESHOLD
            targets = masks > 0.5

            tp = int((predictions & targets).sum().item())
            fp = int((predictions & ~targets).sum().item())
            fn = int((~predictions & targets).sum().item())
            tn = int((~predictions & ~targets).sum().item())

            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

            metrics = calculate_metrics(tp, fp, fn, tn)
            image_results.append({
                "image_id": image_id,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                **metrics
            })

            prediction_array = (
                predictions[0, 0].cpu().numpy().astype(np.uint8) * 255
            )
            Image.fromarray(prediction_array).save(
                PREDICTION_DIR / f"{image_id}_prediction.png"
            )

            print(
                f"{image_id}: Dice={metrics['dice']:.4f}, "
                f"IoU={metrics['iou']:.4f}"
            )

    aggregate_metrics = calculate_metrics(
        total_tp, total_fp, total_fn, total_tn
    )

    metric_names = [
        "dice", "iou", "precision", "recall",
        "specificity", "pixel_accuracy"
    ]

    macro_metrics = {
        name: float(np.mean([row[name] for row in image_results]))
        for name in metric_names
    }

    report = {
        "evaluation": "held_out_test",
        "test_image_count": len(image_results),
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["epoch"],
        "threshold": THRESHOLD,
        "input_size": checkpoint["input_size"],
        "aggregate_pixel_metrics": aggregate_metrics,
        "mean_per_image_metrics": macro_metrics,
        "confusion_totals": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "tn": total_tn
        },
        "test_image_ids": test_ids,
        "per_image_results": image_results
    }

    json_path = OUTPUT_DIR / "cfd_unet_test_report.json"
    csv_path = OUTPUT_DIR / "cfd_unet_test_per_image.csv"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(image_results[0].keys()))
        writer.writeheader()
        writer.writerows(image_results)

    print("\n===== HELD-OUT TEST RESULTS =====")
    print("Test images:", len(image_results))
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Threshold:", THRESHOLD)

    print("\nAggregate pixel metrics:")
    for name, value in aggregate_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nMean per-image metrics:")
    for name, value in macro_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nReport:", json_path)
    print("Per-image CSV:", csv_path)
    print("Prediction masks:", PREDICTION_DIR)
    print("\nTest evaluation completed.")


if __name__ == "__main__":
    main()
