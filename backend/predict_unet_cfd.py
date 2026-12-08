import os
import numpy as np
import torch
from PIL import Image
from train_unet_cfd import SmallUNet

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
image_path = os.path.join(root, "datasets", "CFD", "image", "001.jpg")
truth_path = os.path.join(root, "datasets", "CFD", "masks", "001.png")
model_path = os.path.join(root, "backend", "models", "cfd_unet_best.pth")
out_dir = os.path.join(root, "datasets", "CFD", "mask_preview")
os.makedirs(out_dir, exist_ok=True)

torch.set_num_threads(3)
model = SmallUNet()
checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

original = Image.open(image_path).convert("RGB")
small = original.resize((192, 128), Image.Resampling.BILINEAR)
x = torch.from_numpy(np.asarray(small, dtype=np.float32).copy() / 255.0)
x = x.permute(2, 0, 1).unsqueeze(0)

with torch.no_grad():
    prob = torch.sigmoid(model(x))[0, 0].numpy()

binary = (prob >= 0.5).astype(np.uint8) * 255
pred_small = Image.fromarray(binary)
pred = pred_small.resize(original.size, Image.Resampling.NEAREST)
pred_path = os.path.join(out_dir, "001_unet_prediction.png")
pred.save(pred_path)

arr = np.asarray(pred)
red = Image.new("RGB", original.size, (255, 0, 0))
overlay = Image.composite(Image.blend(original, red, 0.55), original, pred)
overlay_path = os.path.join(out_dir, "001_unet_overlay.png")
overlay.save(overlay_path)

truth = np.asarray(Image.open(truth_path).convert("L")) > 127
guess = np.asarray(pred) > 127
intersection = np.logical_and(truth, guess).sum()
dice = (2 * intersection + 1) / (truth.sum() + guess.sum() + 1)

print("Predicted mask:", pred_path)
print("Prediction overlay:", overlay_path)
print("Predicted crack pixels:", int(guess.sum()))
print("Ground-truth crack pixels:", int(truth.sum()))
print("Sample Dice:", round(float(dice), 4))
print("Probability range:", round(float(prob.min()), 4), round(float(prob.max()), 4))
