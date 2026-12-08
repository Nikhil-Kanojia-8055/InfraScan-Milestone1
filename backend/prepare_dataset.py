
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "SDNET2018"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "prepared"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# SDNET2018 folder names and their labels
FOLDERS = {
    "D/CD": ("Bridge Deck", 1),
    "D/UD": ("Bridge Deck", 0),
    "P/CP": ("Pavement", 1),
    "P/UP": ("Pavement", 0),
    "W/CW": ("Wall", 1),
    "W/UW": ("Wall", 0),
}

records = []

for folder, (surface, cracked) in FOLDERS.items():
    folder_path = DATASET_ROOT / folder

    if not folder_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {folder_path}")

    for path in folder_path.iterdir():
        if path.is_file() and path.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }:
            records.append({
                "image_path": str(path.relative_to(PROJECT_ROOT)),
                "surface_type": surface,
                "label": cracked,
                "class_name": "cracked" if cracked else "uncracked",
            })

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No images found. Check the dataset folder structure.")

# Split 70% training, 15% validation, 15% testing.
# Stratify by surface and crack label to preserve class proportions.
df["stratify_key"] = df["surface_type"] + "_" + df["class_name"]

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["stratify_key"],
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["stratify_key"],
)

for split_df in (train_df, val_df, test_df):
    split_df.drop(columns=["stratify_key"], inplace=True)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("\nDataset preparation completed.")
print(f"Total images: {len(df):,}")
print(f"Training:     {len(train_df):,} ({len(train_df)/len(df):.1%})")
print(f"Validation:   {len(val_df):,} ({len(val_df)/len(df):.1%})")
print(f"Testing:      {len(test_df):,} ({len(test_df)/len(df):.1%})")

print("\nClass distribution by split:")
for name, split_df in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df),
]:
    print(f"\n{name}:")
    print(pd.crosstab(split_df["surface_type"], split_df["class_name"]))

print(f"\nCSV files saved in: {OUTPUT_DIR}")
