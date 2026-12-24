import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def create_graded_mask(mask, radius=5, sigma=2.0):
    """
    Convert a binary 1-pixel-wide loop mask into a wider graded mask
    using a Gaussian intensity falloff from the original centerline.

    The original centerline remains exactly 255.
    Intensity decreases smoothly with Euclidean distance.
    Pixels farther than `radius` from the centerline remain 0.

    Parameters
    ----------
    mask : np.ndarray
        2D grayscale binary mask.

    radius : int
        Maximum distance, in pixels, to expand outward
        from the centerline.

    sigma : float
        Standard deviation of the Gaussian falloff.

    Returns
    -------
    graded : np.ndarray
        uint8 grayscale mask with values in [0, 255].
    """

    # Every nonzero pixel in the original mask is treated
    # as part of the original 1-pixel loop centerline.
    centerline = mask > 0

    # Distance from every pixel to the nearest centerline pixel.
    #
    # centerline pixel -> distance = 0
    # surrounding pixel -> Euclidean distance to nearest centerline
    distance = distance_transform_edt(~centerline)

    # Start with a completely black background.
    graded = np.zeros(mask.shape, dtype=np.float32)

    # Only generate the graded region within the selected radius.
    inside = distance <= radius

    # Gaussian intensity falloff:
    #
    # I(d) = 255 * exp(-d^2 / (2 * sigma^2))
    #
    # For radius=5, sigma=2:
    # d=0 -> 255
    # d=1 -> ~225
    # d=2 -> ~155
    # d=3 -> ~83
    # d=4 -> ~35
    # d=5 -> ~11
    graded[inside] = 255.0 * np.exp(
        -(distance[inside] ** 2) / (2.0 * sigma ** 2)
    )

    # Explicitly preserve the original centerline as 255.
    graded[centerline] = 255.0

    # Convert to an 8-bit grayscale PNG representation.
    graded = np.clip(
        np.rint(graded),
        0,
        255
    ).astype(np.uint8)

    return graded


def get_png_filenames(directory):
    """
    Return the set of PNG filenames in a directory.
    """
    return {
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".png"
    }


def validate_source_split(split_dir, split_name):
    """
    Validate that a train/test split contains matching image-mask
    PNG pairs with exactly the same filenames.
    """

    image_dir = split_dir / "images"
    mask_dir = split_dir / "masks"

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {split_name} image directory: {image_dir}"
        )

    if not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {split_name} mask directory: {mask_dir}"
        )

    image_names = get_png_filenames(image_dir)
    mask_names = get_png_filenames(mask_dir)

    if len(image_names) == 0:
        raise RuntimeError(
            f"No PNG images found in: {image_dir}"
        )

    if len(mask_names) == 0:
        raise RuntimeError(
            f"No PNG masks found in: {mask_dir}"
        )

    # Every image must have a mask with exactly the same filename.
    missing_masks = image_names - mask_names

    # Every mask must have a corresponding image.
    missing_images = mask_names - image_names

    if missing_masks:
        raise RuntimeError(
            f"{split_name}: images without matching masks:\n"
            + "\n".join(sorted(missing_masks))
        )

    if missing_images:
        raise RuntimeError(
            f"{split_name}: masks without matching images:\n"
            + "\n".join(sorted(missing_images))
        )

    print(
        f"{split_name}: validated "
        f"{len(image_names)} image-mask pairs."
    )

    return sorted(image_names)


def process_split(
    source_split_dir,
    output_split_dir,
    split_name,
    radius,
    sigma
):
    """
    Copy the original images and generate graded masks for one
    split (train or test).
    """

    source_image_dir = source_split_dir / "images"
    source_mask_dir = source_split_dir / "masks"

    output_image_dir = output_split_dir / "images"
    output_mask_dir = output_split_dir / "masks"

    # First validate all source pairs before copying/converting.
    filenames = validate_source_split(
        source_split_dir,
        split_name
    )

    # ----------------------------------------------------------
    # Copy original images
    # ----------------------------------------------------------

    print()
    print(f"Copying {split_name} images...")

    shutil.copytree(
        source_image_dir,
        output_image_dir
    )

    # ----------------------------------------------------------
    # Generate graded masks
    # ----------------------------------------------------------

    output_mask_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print(
        f"Generating {len(filenames)} graded "
        f"{split_name} masks..."
    )

    for filename in filenames:

        source_mask_path = source_mask_dir / filename
        output_mask_path = output_mask_dir / filename

        mask = np.array(
            Image.open(source_mask_path).convert("L"),
            dtype=np.uint8
        )

        graded = create_graded_mask(
            mask,
            radius=radius,
            sigma=sigma
        )

        # Save with EXACTLY the same filename as the source mask.
        Image.fromarray(
            graded,
            mode="L"
        ).save(output_mask_path)

    print(
        f"{split_name}: finished generating "
        f"{len(filenames)} graded masks."
    )


def validate_output_dataset(source_root, output_root):
    """
    Final validation to make sure the newly generated dataset has
    exactly the same filenames/pair structure as the source dataset.
    """

    print()
    print("=" * 60)
    print("Validating completed dataset...")
    print("=" * 60)

    for split_name in ["train", "test"]:

        source_images = get_png_filenames(
            source_root / split_name / "images"
        )
        source_masks = get_png_filenames(
            source_root / split_name / "masks"
        )

        output_images = get_png_filenames(
            output_root / split_name / "images"
        )
        output_masks = get_png_filenames(
            output_root / split_name / "masks"
        )

        if output_images != source_images:
            raise RuntimeError(
                f"{split_name}: copied image filenames "
                f"do not exactly match the source."
            )

        if output_masks != source_masks:
            raise RuntimeError(
                f"{split_name}: graded mask filenames "
                f"do not exactly match the source."
            )

        if output_images != output_masks:
            raise RuntimeError(
                f"{split_name}: output image-mask filenames "
                f"do not match."
            )

        print(
            f"{split_name}: "
            f"{len(output_images)} images + "
            f"{len(output_masks)} masks -- OK"
        )

    print()
    print("Dataset validation successful.")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Create a complete StyleGAN3 paired dataset using "
            "Gaussian graded loop masks."
        )
    )

    parser.add_argument(
        "--source",
        default=str(Path(__file__).resolve().parent / "data_train_test_gray"),
        help=(
            "Existing dataset root containing train/images, "
            "train/masks, test/images, and test/masks. "
            "(default: data_train_test_gray)"
        )
    )

    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "data_graded_mask_r5_sigma2"),
        help=(
            "New dataset root. "
            "(default: data_graded_mask_r5_sigma2)"
        )
    )

    parser.add_argument(
        "--radius",
        type=int,
        default=5,
        help="Expansion radius in pixels (default: 5)."
    )

    parser.add_argument(
        "--sigma",
        type=float,
        default=2.0,
        help=(
            "Standard deviation of Gaussian intensity "
            "falloff (default: 2.0)."
        )
    )

    args = parser.parse_args()

    source_root = Path(args.source).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()

    # ----------------------------------------------------------
    # Validate arguments
    # ----------------------------------------------------------

    if args.radius < 1:
        raise ValueError(
            "--radius must be at least 1."
        )

    if args.sigma <= 0:
        raise ValueError(
            "--sigma must be greater than 0."
        )

    if not source_root.is_dir():
        raise FileNotFoundError(
            f"Source dataset does not exist: {source_root}"
        )

    # Do not silently overwrite an existing experimental dataset.
    if output_root.exists():
        raise FileExistsError(
            f"Output directory already exists:\n"
            f"{output_root}\n\n"
            f"Remove or rename it before running this script."
        )

    print("=" * 60)
    print("Creating graded-mask dataset")
    print("=" * 60)
    print(f"Source: {source_root}")
    print(f"Output: {output_root}")
    print(f"Radius: {args.radius}")
    print(f"Sigma:  {args.sigma}")
    print()

    # ----------------------------------------------------------
    # IMPORTANT:
    # Validate BOTH source splits before creating output.
    # ----------------------------------------------------------

    validate_source_split(
        source_root / "train",
        "train"
    )

    validate_source_split(
        source_root / "test",
        "test"
    )

    # Only create the output after the source dataset passes
    # validation.
    output_root.mkdir(
        parents=True,
        exist_ok=False
    )

    # ----------------------------------------------------------
    # Train
    # ----------------------------------------------------------

    process_split(
        source_split_dir=source_root / "train",
        output_split_dir=output_root / "train",
        split_name="train",
        radius=args.radius,
        sigma=args.sigma
    )

    # ----------------------------------------------------------
    # Test
    # ----------------------------------------------------------

    process_split(
        source_split_dir=source_root / "test",
        output_split_dir=output_root / "test",
        split_name="test",
        radius=args.radius,
        sigma=args.sigma
    )

    # ----------------------------------------------------------
    # Final verification
    # ----------------------------------------------------------

    validate_output_dataset(
        source_root,
        output_root
    )

    print()
    print("=" * 60)
    print("Finished.")
    print(f"New dataset: {output_root}")
    print("=" * 60)


if __name__ == "__main__":
    main()
