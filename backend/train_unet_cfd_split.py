import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from train_unet_cfd import CrackDataset, SmallUNet

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "datasets" / "CFD" / "split_manifest_seed42.json"
MODEL_DIR = ROOT / "backend" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 10
BATCH_SIZE = 2
THRESHOLD = 0.5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(3)

def calculate_dice(model, loader):
    tp = fp = fn = 0

    model.eval()
    with torch.no_grad():
        for x, y in loader:
            probabilities = torch.sigmoid(model(x))
            pred = probabilities >= THRESHOLD
            target = y >= 0.5

            tp += torch.logical_and(pred, target).sum().item()
            fp += torch.logical_and(pred, ~target).sum().item()
            fn += torch.logical_and(~pred, target).sum().item()

    return (2 * tp + 1) / (2 * tp + fp + fn + 1)

def main():
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Split manifest missing: {MANIFEST}")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dataset = CrackDataset()

    pair_ids = {
        Path(image_path).stem: index
        for index, (image_path, _) in enumerate(dataset.pairs)
    }

    train_ids = manifest["train"]
    val_ids = manifest["validation"]
    test_ids = manifest["test"]

    all_ids = train_ids + val_ids + test_ids

    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("Split manifest contains overlapping IDs.")

    if set(all_ids) != set(pair_ids):
        raise RuntimeError("Manifest IDs do not match the current CFD dataset.")

    train_indices = [pair_ids[name] for name in train_ids]
    val_indices = [pair_ids[name] for name in val_ids]

    train_set = Subset(dataset, train_indices)
    val_set = Subset(dataset, val_indices)

    generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = SmallUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([30.0])
    )

    model_path = MODEL_DIR / "cfd_unet_split42_best.pth"
    metrics_path = MODEL_DIR / "cfd_unet_split42_metrics.json"

    best_val_loss = float("inf")
    history = []

    print("Device: CPU")
    print("Training images:", len(train_set))
    print("Validation images:", len(val_set))
    print("Reserved test images:", len(test_ids))
    print("Input size: 192x128")
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Validation threshold:", THRESHOLD)
    print("Test images will not be used during training.")

    start = time.time()

    for epoch in range(EPOCHS):
        model.train()
        train_sum = 0.0

        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_sum += loss.item()

        model.eval()
        val_sum = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                val_sum += criterion(model(x), y).item()

        train_loss = train_sum / max(1, len(train_loader))
        val_loss = val_sum / max(1, len(val_loader))
        val_dice = calculate_dice(model, val_loader)

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice_threshold_0.5": val_dice
        }
        history.append(record)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_dice={val_dice:.4f}",
            flush=True
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "input_size": [192, 128],
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "val_dice_threshold_0.5": val_dice,
                "seed": SEED,
                "threshold": THRESHOLD
            }, model_path)

    metrics_path.write_text(
        json.dumps(history, indent=2),
        encoding="utf-8"
    )

    print("\nTraining completed.")
    print("Best checkpoint:", model_path)
    print("Training history:", metrics_path)
    print("Elapsed minutes:", round((time.time() - start) / 60, 2))

if __name__ == "__main__":
    main()
