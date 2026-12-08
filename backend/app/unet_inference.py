import os
import sys
from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)

from train_unet_cfd import SmallUNet

MODEL_PATH = os.getenv(
    "UNET_MODEL_PATH",
    "/app/models/cfd_unet_best.pth"
)
THRESHOLD = 0.5


@lru_cache(maxsize=1)
def get_unet():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError("U-Net checkpoint unavailable")

    torch.set_num_threads(3)
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = SmallUNet()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint


def _measure_mask_geometry(mask_array):
    binary = (mask_array.astype(np.uint8) * 255)
    crack_area = int(np.count_nonzero(binary))

    if crack_area == 0:
        return {
            "crack_area_pixels": 0,
            "skeleton_length_pixels": 0,
            "max_width_pixels": 0.0,
            "mean_width_pixels": 0.0,
            "component_count": 0,
            "measurement_units": "pixels",
            "note": "Image-pixel estimates only; physical dimensions require calibration."
        }

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8
    )

    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    padded = cv2.copyMakeBorder(
        binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )
    changed = True
    iterations = 0

    while changed and iterations < 100:
        changed = False
        iterations += 1

        for step in (0, 1):
            center = padded[1:-1, 1:-1]
            neighbors = [
                padded[:-2, 1:-1],
                padded[:-2, 2:],
                padded[1:-1, 2:],
                padded[2:, 2:],
                padded[2:, 1:-1],
                padded[2:, :-2],
                padded[1:-1, :-2],
                padded[:-2, :-2]
            ]

            neighbor_count = sum(
                (item > 0).astype(np.uint8) for item in neighbors
            )

            transitions = sum(
                ((neighbors[i] == 0) &
                 (neighbors[(i + 1) % 8] > 0)).astype(np.uint8)
                for i in range(8)
            )

            n = neighbors
            condition_a = (
                (n[0] * n[2] * n[4] == 0) &
                (n[2] * n[4] * n[6] == 0)
            )
            condition_b = (
                (n[0] * n[2] * n[6] == 0) &
                (n[0] * n[4] * n[6] == 0)
            )

            condition = condition_a if step == 0 else condition_b

            remove = (
                (center > 0) &
                (neighbor_count >= 2) &
                (neighbor_count <= 6) &
                (transitions == 1) &
                condition
            )

            if np.any(remove):
                padded[1:-1, 1:-1][remove] = 0
                changed = True

    skeleton = padded[1:-1, 1:-1]
    skeleton_pixels = skeleton > 0
    skeleton_length = int(np.count_nonzero(skeleton_pixels))

    widths = distance[skeleton_pixels] * 2.0
    max_width = float(np.max(widths)) if widths.size else 0.0
    mean_width = float(np.mean(widths)) if widths.size else 0.0

    return {
        "crack_area_pixels": crack_area,
        "skeleton_length_pixels": skeleton_length,
        "max_width_pixels": round(max_width, 2),
        "mean_width_pixels": round(mean_width, 2),
        "component_count": int(count - 1),
        "measurement_units": "pixels",
        "note": "Image-pixel estimates only; physical dimensions require calibration."
    }

def predict_unet(image_bgr, mask_path, overlay_path):
    model, checkpoint = get_unet()

    if list(checkpoint.get("input_size", [])) != [192, 128]:
        raise RuntimeError("Unexpected U-Net input dimensions")

    height, width = image_bgr.shape[:2]

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    original = Image.fromarray(rgb)

    small = original.resize(
        (192, 128),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(small, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

    with torch.inference_mode():
        probabilities = torch.sigmoid(model(tensor))[0, 0].numpy()

    binary = (probabilities >= THRESHOLD).astype(np.uint8) * 255

    mask = Image.fromarray(binary).resize(
        (width, height),
        Image.Resampling.NEAREST
    )

    mask.save(mask_path)

    mask_array = np.asarray(mask) > 127
    overlay_array = np.asarray(original).copy()

    red = np.array([255, 0, 0], dtype=np.float32)
    overlay_array[mask_array] = (
        overlay_array[mask_array].astype(np.float32) * 0.45
        + red * 0.55
    ).clip(0, 255).astype(np.uint8)

    Image.fromarray(overlay_array).save(overlay_path)

    pixel_ratio = float(mask_array.mean() * 100.0)
    geometry = _measure_mask_geometry(mask_array)

    return {
        "model": "CFD Small U-Net",
        "status": "success",
        "threshold": THRESHOLD,
        "crack_pixel_ratio_percent": round(pixel_ratio, 4),
        "mask_url": "/media/processed/" + os.path.basename(mask_path),
        "overlay_url": "/media/processed/" + os.path.basename(overlay_path),
        "input_size": [192, 128],
        "checkpoint_epoch": checkpoint.get("epoch"),
        "geometry": geometry
    }
