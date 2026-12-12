from pathlib import Path
from PIL import Image, ImageOps, ImageDraw


# ============================================================
# SETTINGS
# ============================================================

INPUT_DIR = Path(
    "/home/xingyy/Desktop/GAN/stylegan3/"
    "StyleGAN3_CD/test_from_models/"
    "L9-L11_x1.05/comparisons"
)

OUTPUT_FILE = INPUT_DIR / "all_test_results_rows.png"

# Small separator between samples.
ROW_GAP = 5

# Add sample filename on the left/top of each row?
# Set to False if you want ONLY the original comparison images.
ADD_LABELS = False

LABEL_HEIGHT = 30


# ============================================================
# FIND SAMPLE IMAGES
# ============================================================

sample_files = sorted(
    INPUT_DIR.glob("sample_*.png")
)

if not sample_files:
    raise RuntimeError(
        f"No sample_*.png files found in:\n{INPUT_DIR}"
    )

print(f"Found {len(sample_files)} sample images.")

for path in sample_files:
    print(f"  {path.name}")


# ============================================================
# LOAD IMAGES
# ============================================================

images = []

for path in sample_files:

    with Image.open(path) as img:
        images.append(
            (
                path.name,
                img.convert("RGB").copy()
            )
        )


# ============================================================
# DETERMINE OUTPUT SIZE
# ============================================================

max_width = max(
    img.width
    for _, img in images
)

if ADD_LABELS:

    total_height = sum(
        img.height + LABEL_HEIGHT
        for _, img in images
    )

else:

    total_height = sum(
        img.height
        for _, img in images
    )

total_height += (
    ROW_GAP
    * (len(images) - 1)
)


# ============================================================
# CREATE COMBINED IMAGE
# ============================================================

combined = Image.new(
    "RGB",
    (max_width, total_height),
    color="black"
)

draw = ImageDraw.Draw(combined)

current_y = 0


# ============================================================
# ADD EACH SAMPLE AS ONE ROW
# ============================================================

for filename, img in images:

    if ADD_LABELS:

        draw.text(
            (10, current_y + 7),
            filename,
            fill="white"
        )

        current_y += LABEL_HEIGHT

    # Center the row if image widths differ.
    x = (
        max_width - img.width
    ) // 2

    combined.paste(
        img,
        (x, current_y)
    )

    current_y += img.height
    current_y += ROW_GAP


# ============================================================
# SAVE
# ============================================================

combined.save(
    OUTPUT_FILE,
    format="PNG"
)

print()
print("=" * 70)
print("DONE")
print("=" * 70)
print(f"Output: {OUTPUT_FILE}")
print(
    f"Final size: "
    f"{combined.width} x {combined.height}"
)