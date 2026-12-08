import os, glob, random, json, time
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "datasets", "CFD")
MASK_DIR = os.path.join(DATA, "masks")
IMAGE_DIR = os.path.join(DATA, "image")
MODEL_DIR = os.path.join(ROOT, "backend", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(3)

class CrackDataset(Dataset):
    def __init__(self):
        self.pairs = []
        for mask_path in sorted(glob.glob(os.path.join(MASK_DIR, "*.png"))):
            stem = os.path.splitext(os.path.basename(mask_path))[0]
            image_path = os.path.join(IMAGE_DIR, stem + ".jpg")
            if os.path.isfile(image_path):
                self.pairs.append((image_path, mask_path))
        if not self.pairs:
            raise RuntimeError("No matching CFD image-mask pairs found.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]
        image = Image.open(image_path).convert("RGB").resize((192, 128), Image.Resampling.BILINEAR)
        mask = Image.open(mask_path).convert("L").resize((192, 128), Image.Resampling.NEAREST)
        x = np.asarray(image, dtype=np.float32).copy() / 255.0
        y = (np.asarray(mask, dtype=np.uint8).copy() > 127).astype(np.float32)
        x = torch.from_numpy(x).permute(2, 0, 1)
        y = torch.from_numpy(y).unsqueeze(0)
        return x, y

def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.ReLU(inplace=True)
    )

class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = block(3, 16)
        self.e2 = block(16, 32)
        self.e3 = block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.mid = block(64, 128)
        self.u3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.d3 = block(128, 64)
        self.u2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.d2 = block(64, 32)
        self.u1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.d1 = block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(self.pool(a))
        c = self.e3(self.pool(b))
        z = self.mid(self.pool(c))
        z = self.d3(torch.cat([self.u3(z), c], dim=1))
        z = self.d2(torch.cat([self.u2(z), b], dim=1))
        z = self.d1(torch.cat([self.u1(z), a], dim=1))
        return self.out(z)

def dice_score(logits, target):
    pred = torch.sigmoid(logits) > 0.2
    target = target > 0.5
    intersection = (pred & target).sum().item()
    denom = pred.sum().item() + target.sum().item()
    return (2.0 * intersection + 1) / (denom + 1)

def main():
    dataset = CrackDataset()
    n_val = max(1, round(len(dataset) * 0.2))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )
    train_loader = DataLoader(train_set, batch_size=2, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=2, shuffle=False, num_workers=0)

    model = SmallUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([30.0]))
    best_loss = float("inf")
    model_path = os.path.join(MODEL_DIR, "cfd_unet_best.pth")
    history = []

    print("Device: CPU")
    print("Matched pairs:", len(dataset), "| Train:", n_train, "| Validation:", n_val)
    print("Input size: 192x128 | Batch size: 2 | Epochs: 10")
    start = time.time()

    for epoch in range(10):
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
        dice_sum = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                val_sum += criterion(logits, y).item()
                dice_sum += dice_score(logits, y)

        train_loss = train_sum / max(1, len(train_loader))
        val_loss = val_sum / max(1, len(val_loader))
        val_dice = dice_sum / max(1, len(val_loader))
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice
        })
        print(f"Epoch {epoch+1}/10 | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_dice={val_dice:.4f}", flush=True)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "input_size": [192, 128],
                "mask_label": 2,
                "epoch": epoch + 1,
                "val_loss": val_loss
            }, model_path)

    metrics_path = os.path.join(MODEL_DIR, "cfd_unet_training_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("Training complete.")
    print("Best model:", model_path)
    print("Metrics:", metrics_path)
    print(f"Elapsed minutes: {(time.time()-start)/60:.1f}")

if __name__ == "__main__":
    main()
