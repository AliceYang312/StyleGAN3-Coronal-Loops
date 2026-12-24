"""Apply histogram equalization to a specified grayscale image or grid."""
import argparse
from pathlib import Path
import sys
from PIL import Image, ImageOps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Input image or generated-image grid')
    parser.add_argument('--output', type=Path, help='Default: INPUT_STEM_hist_equalized.png beside the input')
    args = parser.parse_args(argv)
    source = args.input.expanduser().resolve()
    output = (args.output.expanduser().resolve() if args.output else
              source.with_name(source.stem + '_hist_equalized.png'))
    if not source.is_file():
        parser.error(f'Input image does not exist: {source}')
    if source == output:
        parser.error('Input and output must be different files')
    with Image.open(source) as image:
        result = ImageOps.equalize(image.convert('L'))
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
    print(f'Saved: {output}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
