import os
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# Configuration
# ============================================================

BASE_DIR = "/home/xingyy/Desktop/GAN/stylegan3/StyleGAN3_CD"

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "test_from_models"
)

OUTDIR = os.path.join(
    BASE_DIR,
    "grid_search_comparisons"
)

NUM_TEST_SAMPLES = 16
SAMPLES_PER_FIGURE = 4

IMAGE_SIZE = 512

# test_gs.py used a 40-pixel header above each image.
SOURCE_HEADER_HEIGHT = 40


# ============================================================
# Model order
# ============================================================
#
# The order here determines the row order in the final figure.
# ============================================================

MODELS = [
    "L8-L11_x1.05",
    "L8-L11_x1.10",
    "L8-L11_x1.15",

    "L9-L11_x1.05",
    "L9-L11_x1.10",
    "L9-L11_x1.15",

    "L10-L11_x1.05",
    "L10-L11_x1.10",
    "L10-L11_x1.15",
]


# ============================================================
# Final figure layout
# ============================================================

ROW_LABEL_WIDTH = 180

COLUMN_GAP = 10
ROW_GAP = 10

TOP_HEADER_HEIGHT = 50

BACKGROUND = 0
TEXT_COLOR = 255


# ============================================================
# Create output directory
# ============================================================

os.makedirs(
    OUTDIR,
    exist_ok=True
)


# ============================================================
# Helper: load original comparison panel
# ============================================================

def load_comparison(model_name, sample_idx):

    path = os.path.join(
        RESULTS_DIR,
        model_name,
        "comparisons",
        f"sample_{sample_idx:03d}.png"
    )

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Could not find:\n{path}"
        )

    return Image.open(path).convert("L")


# ============================================================
# Helper: extract MASK
# ============================================================

def extract_mask(panel):

    left = 0
    upper = SOURCE_HEADER_HEIGHT

    right = IMAGE_SIZE
    lower = SOURCE_HEADER_HEIGHT + IMAGE_SIZE

    return panel.crop(
        (
            left,
            upper,
            right,
            lower,
        )
    )


# ============================================================
# Helper: extract REAL
# ============================================================

def extract_real(panel):

    left = IMAGE_SIZE
    upper = SOURCE_HEADER_HEIGHT

    right = IMAGE_SIZE * 2
    lower = SOURCE_HEADER_HEIGHT + IMAGE_SIZE

    return panel.crop(
        (
            left,
            upper,
            right,
            lower,
        )
    )


# ============================================================
# Helper: extract GENERATED
# ============================================================

def extract_generated(panel):

    left = IMAGE_SIZE * 2
    upper = SOURCE_HEADER_HEIGHT

    right = IMAGE_SIZE * 3
    lower = SOURCE_HEADER_HEIGHT + IMAGE_SIZE

    return panel.crop(
        (
            left,
            upper,
            right,
            lower,
        )
    )


# ============================================================
# Font
# ============================================================

try:
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        20
    )

    header_font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        22
    )

except OSError:

    font = ImageFont.load_default()
    header_font = ImageFont.load_default()


# ============================================================
# Use first model as source for MASK and REAL
# ============================================================
#
# MASK and REAL are identical across models because test_gs.py
# evaluated every model on the same 16 held-out test pairs.
#
# ============================================================

REFERENCE_MODEL = MODELS[0]


# ============================================================
# Rows in final comparison
# ============================================================

ROW_LABELS = [
    "MASK",
    "REAL",
] + MODELS

NUM_ROWS = len(ROW_LABELS)


# ============================================================
# Build figures
# ============================================================

figure_number = 1

for start_idx in range(
    0,
    NUM_TEST_SAMPLES,
    SAMPLES_PER_FIGURE
):

    end_idx = min(
        start_idx + SAMPLES_PER_FIGURE,
        NUM_TEST_SAMPLES
    )

    sample_indices = list(
        range(start_idx, end_idx)
    )

    num_columns = len(sample_indices)


    # --------------------------------------------------------
    # Calculate canvas dimensions
    # --------------------------------------------------------

    canvas_width = (
        ROW_LABEL_WIDTH
        + num_columns * IMAGE_SIZE
        + (num_columns - 1) * COLUMN_GAP
    )

    canvas_height = (
        TOP_HEADER_HEIGHT
        + NUM_ROWS * IMAGE_SIZE
        + (NUM_ROWS - 1) * ROW_GAP
    )


    # --------------------------------------------------------
    # Create canvas
    # --------------------------------------------------------

    canvas = Image.new(
        "L",
        (
            canvas_width,
            canvas_height
        ),
        color=BACKGROUND
    )

    draw = ImageDraw.Draw(canvas)


    # --------------------------------------------------------
    # Column labels
    # --------------------------------------------------------

    for column_idx, sample_idx in enumerate(
        sample_indices
    ):

        x = (
            ROW_LABEL_WIDTH
            + column_idx
            * (IMAGE_SIZE + COLUMN_GAP)
        )

        label = f"Sample {sample_idx}"

        draw.text(
            (
                x + IMAGE_SIZE // 2,
                15
            ),
            label,
            font=header_font,
            fill=TEXT_COLOR,
            anchor="mm"
        )


    # ========================================================
    # MASK row
    # ========================================================

    row_idx = 0

    y = (
        TOP_HEADER_HEIGHT
        + row_idx
        * (IMAGE_SIZE + ROW_GAP)
    )

    draw.text(
        (
            10,
            y + IMAGE_SIZE // 2
        ),
        "MASK",
        font=header_font,
        fill=TEXT_COLOR,
        anchor="lm"
    )

    for column_idx, sample_idx in enumerate(
        sample_indices
    ):

        panel = load_comparison(
            REFERENCE_MODEL,
            sample_idx
        )

        image = extract_mask(panel)

        x = (
            ROW_LABEL_WIDTH
            + column_idx
            * (IMAGE_SIZE + COLUMN_GAP)
        )

        canvas.paste(
            image,
            (x, y)
        )

        panel.close()


    # ========================================================
    # REAL row
    # ========================================================

    row_idx = 1

    y = (
        TOP_HEADER_HEIGHT
        + row_idx
        * (IMAGE_SIZE + ROW_GAP)
    )

    draw.text(
        (
            10,
            y + IMAGE_SIZE // 2
        ),
        "REAL",
        font=header_font,
        fill=TEXT_COLOR,
        anchor="lm"
    )

    for column_idx, sample_idx in enumerate(
        sample_indices
    ):

        panel = load_comparison(
            REFERENCE_MODEL,
            sample_idx
        )

        image = extract_real(panel)

        x = (
            ROW_LABEL_WIDTH
            + column_idx
            * (IMAGE_SIZE + COLUMN_GAP)
        )

        canvas.paste(
            image,
            (x, y)
        )

        panel.close()


    # ========================================================
    # Generated-image rows
    # ========================================================

    for model_offset, model_name in enumerate(
        MODELS
    ):

        row_idx = model_offset + 2

        y = (
            TOP_HEADER_HEIGHT
            + row_idx
            * (IMAGE_SIZE + ROW_GAP)
        )

        # ----------------------------------------------------
        # Row label
        # ----------------------------------------------------

        display_name = model_name.replace(
            "_x",
            " x"
        )

        draw.text(
            (
                10,
                y + IMAGE_SIZE // 2
            ),
            display_name,
            font=font,
            fill=TEXT_COLOR,
            anchor="lm"
        )


        # ----------------------------------------------------
        # Generated images
        # ----------------------------------------------------

        for column_idx, sample_idx in enumerate(
            sample_indices
        ):

            panel = load_comparison(
                model_name,
                sample_idx
            )

            image = extract_generated(panel)

            x = (
                ROW_LABEL_WIDTH
                + column_idx
                * (IMAGE_SIZE + COLUMN_GAP)
            )

            canvas.paste(
                image,
                (x, y)
            )

            panel.close()


    # ========================================================
    # Save figure
    # ========================================================

    output_path = os.path.join(
        OUTDIR,
        f"comparison_{figure_number:02d}_"
        f"samples_{start_idx:02d}-{end_idx - 1:02d}.png"
    )

    canvas.save(
        output_path
    )

    print(
        f"Saved: {output_path}"
    )

    figure_number += 1


# ============================================================
# Finished
# ============================================================

print()
print("Done.")
print("Comparison figures saved under:")
print(OUTDIR)