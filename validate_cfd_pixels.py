from pathlib import Path
from PIL import Image
import numpy as np

mask_dir = Path(r"D:\InfraScan_Milestone1\datasets\CFD\masks")

all_values = set()
stats = []

for path in sorted(mask_dir.glob("*.png")):
    with Image.open(path) as mask:
        arr = np.array(mask)
        all_values.update(np.unique(arr).tolist())

        foreground = np.count_nonzero(arr == 255)
        total = arr.size
        ratio = foreground / total * 100

        stats.append((path.name, ratio))

print("Total masks:", len(stats))
print("All unique pixel values:", sorted(all_values))

print("\nLowest foreground coverage:")
for name, ratio in sorted(stats, key=lambda x: x[1])[:5]:
    print(name, f"{ratio:.2f}%")

print("\nHighest foreground coverage:")
for name, ratio in sorted(stats, key=lambda x: x[1], reverse=True)[:5]:
    print(name, f"{ratio:.2f}%")

print("\nNon-binary masks:", all_values - {0, 255})
