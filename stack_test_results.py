"""Stack comparison panels from a chosen test run."""
import argparse
from pathlib import Path
import sys
from PIL import Image, ImageDraw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True, help='Directory containing sample_*.png panels')
    parser.add_argument('--output', type=Path, help='Default: all_test_results_rows.png in the input directory')
    parser.add_argument('--row-gap', type=int, default=5)
    parser.add_argument('--add-labels', action='store_true')
    args = parser.parse_args(argv)
    INPUT_DIR = args.input_dir.expanduser().resolve()
    if not INPUT_DIR.is_dir():
        parser.error(f'Input directory does not exist: {INPUT_DIR}')
    if args.row_gap < 0:
        parser.error('--row-gap must be nonnegative')
    OUTPUT_FILE = (args.output.expanduser().resolve() if args.output else INPUT_DIR / 'all_test_results_rows.png')
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    ROW_GAP, ADD_LABELS, LABEL_HEIGHT = args.row_gap, args.add_labels, 30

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

if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
