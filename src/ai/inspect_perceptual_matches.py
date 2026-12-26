from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = ROOT / "experiments/perceptual_split_matches_32b.csv"
OUTPUT_PATH = ROOT / "experiments/perceptual_match_contact_sheet_32c.png"

matches = pd.read_csv(CSV_PATH)

if matches.empty:
    print("No matches to inspect.")
    raise SystemExit

canvas_width = 1100
image_width = 500
image_height = 300
row_height = 370

canvas = Image.new(
    "RGB",
    (canvas_width, len(matches) * row_height),
    "white"
)

draw = ImageDraw.Draw(canvas)

for index, row in matches.iterrows():

    y = index * row_height

    train_path = ROOT / row["train_image"]
    dev_path = ROOT / row["development_image"]

    with Image.open(train_path) as img:
        train_img = img.convert("RGB")
        train_img.thumbnail((image_width, image_height))

    with Image.open(dev_path) as img:
        dev_img = img.convert("RGB")
        dev_img.thumbnail((image_width, image_height))

    draw.text(
        (10, y + 5),
        f"PAIR {index + 1} - TRAINING",
        fill="black"
    )

    draw.text(
        (560, y + 5),
        f"PAIR {index + 1} - DEVELOPMENT",
        fill="black"
    )

    canvas.paste(train_img, (10, y + 30))
    canvas.paste(dev_img, (560, y + 30))

    draw.text(
        (10, y + 340),
        f"Distance: {row['hamming_distance']}",
        fill="black"
    )

canvas.save(OUTPUT_PATH)

print("EXPERIMENT 32C COMPLETED")
print(f"Comparison image: {OUTPUT_PATH}")
