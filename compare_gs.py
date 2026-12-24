"""Assemble model comparisons from the selected test-results directory."""
import argparse
import os
from pathlib import Path
import re
import sys
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'test_from_models')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'grid_search_comparisons')
    parser.add_argument('--models', nargs='+', help='Model subdirectories in row order; default: discover all with comparisons/')
    parser.add_argument('--num-samples', type=int, help='Limit to the first N sample indices; default: all')
    parser.add_argument('--samples-per-figure', type=int, default=4)
    parser.add_argument('--font', help='Optional font filename or path; otherwise use a portable fallback')
    args = parser.parse_args(argv)
    if args.font:
        args.font = str(Path(args.font).expanduser())
    RESULTS_DIR = args.results_dir.expanduser().resolve()
    OUTDIR = args.outdir.expanduser().resolve()
    if not RESULTS_DIR.is_dir():
        parser.error(f'Results directory does not exist: {RESULTS_DIR}')
    if args.samples_per_figure < 1 or (args.num_samples is not None and args.num_samples < 1):
        parser.error('Sample counts must be positive')
    MODELS = args.models or sorted(p.name for p in RESULTS_DIR.iterdir()
                                  if p.is_dir() and (p / 'comparisons').is_dir())
    if not MODELS:
        parser.error(f'No model comparison directories found in: {RESULTS_DIR}')
    panel_paths = {}
    for model in MODELS:
        files = {}
        for path in (RESULTS_DIR / model / 'comparisons').glob('sample_*.png'):
            match = re.fullmatch(r'sample_(\d+)\.png', path.name)
            if match:
                index = int(match[1])
                if index in files:
                    parser.error(f'Duplicate sample index {index} in {path.parent}')
                files[index] = path
        if not files:
            parser.error(f'No sample panels in {RESULTS_DIR / model / "comparisons"}')
        panel_paths[model] = files
    SAMPLE_IDS = sorted(panel_paths[MODELS[0]])
    if any(set(files) != set(SAMPLE_IDS) for files in panel_paths.values()):
        parser.error('Models must contain matching sample indices')
    if args.num_samples is not None:
        SAMPLE_IDS = SAMPLE_IDS[:args.num_samples]
    NUM_TEST_SAMPLES = len(SAMPLE_IDS)
    SAMPLES_PER_FIGURE = args.samples_per_figure
    SOURCE_HEADER_HEIGHT = 40
    with Image.open(panel_paths[MODELS[0]][SAMPLE_IDS[0]]) as first:
        IMAGE_SIZE = first.width // 3
    for model in MODELS:
        for index in SAMPLE_IDS:
            with Image.open(panel_paths[model][index]) as panel:
                if panel.size != (IMAGE_SIZE * 3, IMAGE_SIZE + SOURCE_HEADER_HEIGHT):
                    parser.error(f'Unexpected MASK | REAL | FAKE panel size: {panel_paths[model][index]}')
    ROW_LABEL_WIDTH, COLUMN_GAP, ROW_GAP = 180, 10, 10
    TOP_HEADER_HEIGHT, BACKGROUND, TEXT_COLOR = 50, 0, 255
    OUTDIR.mkdir(parents=True, exist_ok=True)

    def load_comparison(model_name, sample_idx):

        path = panel_paths[model_name][sample_idx]
        with Image.open(path) as image:
            return image.convert("L")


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
        font = ImageFont.truetype(args.font or "DejaVuSans.ttf", 20)
        header_font = ImageFont.truetype(args.font or "DejaVuSans-Bold.ttf", 22)
    except OSError:
        if args.font:
            raise ValueError(f"Cannot load --font: {args.font}")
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

        sample_indices = SAMPLE_IDS[start_idx:end_idx]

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

if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
