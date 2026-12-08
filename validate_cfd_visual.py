from pathlib import Path
from PIL import Image, ImageDraw

root = Path("datasets/CFD")
out = root / "eda_results"
out.mkdir(exist_ok=True)

samples = ["001", "015", "049", "097", "118"]
tiles = []

for name in samples:
    image_path = root / "image" / f"{name}.jpg"
    mask_path = root / "masks" / f"{name}.png"

    if not image_path.exists() or not mask_path.exists():
        print("MISSING:", name)
        continue

    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    # Red overlay shows the annotated crack pixels.
    overlay = image.copy()
    red = Image.new("RGB", image.size, (255, 0, 0))
    overlay.paste(red, mask=mask)

    preview = Image.new("RGB", (image.width * 2, image.height + 30), "white")
    preview.paste(image, (0, 30))
    preview.paste(overlay, (image.width, 30))

    draw = ImageDraw.Draw(preview)
    draw.text((10, 8), f"{name} - Original", fill="black")
    draw.text((image.width + 10, 8), f"{name} - Red mask overlay", fill="black")
    tiles.append(preview)

if tiles:
    sheet = Image.new(
        "RGB",
        (tiles[0].width, sum(t.height for t in tiles)),
        "white"
    )
    y = 0
    for tile in tiles:
        sheet.paste(tile, (0, y))
        y += tile.height

    path = out / "cfd_visual_check.jpg"
    sheet.save(path, quality=85)
    print("Preview saved:", path.resolve())
else:
    print("No previews generated.")
