
from pathlib import Path
from collections import Counter

DATASET_DIR = Path(__file__).resolve().parent.parent / "datasets" / "SDNET2018"

print("Dataset path:", DATASET_DIR)
print("Dataset exists:", DATASET_DIR.exists())

if DATASET_DIR.exists():
    for folder in sorted(DATASET_DIR.iterdir()):
        if folder.is_dir():
            images = [
                f for f in folder.rglob("*")
                if f.is_file() and f.suffix.lower() in
                {".jpg", ".jpeg", ".png"}
            ]
            print(f"{folder.name}: {len(images)} images")

            for subfolder in sorted(folder.iterdir()):
                if subfolder.is_dir():
                    count = sum(
                        1 for f in subfolder.rglob("*")
                        if f.is_file() and f.suffix.lower()
                        in {".jpg", ".jpeg", ".png"}
                    )
                    print(f"  {subfolder.name}: {count} images")
else:
    print("Check the dataset folder location.")
