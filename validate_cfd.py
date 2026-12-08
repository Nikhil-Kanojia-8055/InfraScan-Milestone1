from pathlib import Path
from PIL import Image
import numpy as np

p = Path(r"D:\InfraScan_Milestone1\datasets\CFD")
masks = sorted((p / "masks").glob("*.png"))

matched = 0
mismatch = []
empty = []

print("===== CFD MASK VALIDATION =====")

for m in masks:
    img_path = p / "image" / (m.stem + ".jpg")

    if not img_path.exists():
        continue

    with Image.open(img_path) as img, Image.open(m) as mask:
        arr = np.array(mask)
        matched += 1

        if img.size != mask.size:
            mismatch.append(m.name)

        if np.count_nonzero(arr) == 0:
            empty.append(m.name)

        if matched <= 10:
            print(
                m.name,
                "Image:", img.size,
                "Mask:", mask.size,
                "Mode:", mask.mode,
                "Values:", np.unique(arr)[:10].tolist(),
                "Nonzero:", np.count_nonzero(arr)
            )

print("\nMatched pairs:", matched)
print("Dimension mismatches:", mismatch)
print("Empty masks:", empty)
