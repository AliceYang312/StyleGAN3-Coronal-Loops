"""Evaluate explicitly selected checkpoints on shared held-out masks and latents."""

import argparse
import os
from pathlib import Path
import sys

from local_utils import load_network_manifest, validate_split, write_json

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-json', type=Path, required=True,
                        help='JSON object: model label -> checkpoint path (relative to the JSON file)')
    parser.add_argument('--test-data', type=Path, default=ROOT / 'data_train_test_gray/test')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'test_from_models')
    parser.add_argument('--batch-gpu', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true', help='Validate paths and all pairs without loading models or using CUDA')
    args = parser.parse_args(argv)
    if args.batch_gpu < 1 or not 0 <= args.seed < 2**32:
        parser.error('--batch-gpu must be positive and --seed must be in [0, 2**32)')
    network_paths = load_network_manifest(args.models_json)
    info = validate_split(args.test_data)
    OUTDIR = args.outdir.expanduser().resolve()
    TEST_DATA = info['path']
    BATCH_GPU, SEED = args.batch_gpu, args.seed
    if args.dry_run:
        print(f"Validated {len(network_paths)} checkpoint paths and {info['count']} test pairs.")
        for name, path in network_paths.items():
            print(f'{name}: {path}')
        print(f'Output: {OUTDIR}; no inference performed.')
        return
    if OUTDIR.exists() and (not OUTDIR.is_dir() or any(OUTDIR.iterdir())):
        parser.error(f'Output must be new or empty: {OUTDIR}')

    import csv
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from skimage.metrics import structural_similarity as ssim
    import dnnlib
    import legacy
    from training.training_loop import save_image_grid

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use an NVIDIA GPU or --dry-run for path checks.')
    device = torch.device('cuda')
    OUTDIR.mkdir(parents=True, exist_ok=True)
    write_json(OUTDIR / 'models_used.json', network_paths)

    def real_to_uint8(img):
        """
        Convert real dataset image to H x W uint8 [0, 255].
        """

        img = np.asarray(img)

        if img.ndim == 3:
            img = img[0]

        return np.clip(
            img,
            0,
            255
        ).astype(np.uint8)


    def mask_to_uint8(mask):
        """
        Convert mask to H x W uint8 [0, 255].
        """

        mask = np.asarray(mask)

        if mask.ndim == 3:
            mask = mask[0]

        return np.clip(
            mask,
            0,
            255
        ).astype(np.uint8)


    def fake_to_uint8(img):
        """
        Convert StyleGAN output [-1, 1]
        to H x W uint8 [0, 255].
        """

        img = np.asarray(img)

        if img.ndim == 3:
            img = img[0]

        img = img * 127.5 + 128

        return np.clip(
            img,
            0,
            255
        ).astype(np.uint8)


    # ============================================================
    # Load first model to determine resolution
    # ============================================================

    first_model_name = list(network_paths.keys())[0]
    first_network_path = network_paths[first_model_name]

    print()
    print("Loading first network to initialize test dataset...")
    print(first_network_path)

    with open(first_network_path, "rb") as f:
        network_data = legacy.load_network_pkl(f)

    G_first = (
        network_data["G_ema"]
        .to(device)
        .eval()
        .requires_grad_(False)
    )

    resolution = G_first.img_resolution

    print("Resolution:", resolution)
    print("Channels:", G_first.img_channels)


    # ============================================================
    # Load held-out TEST dataset ONCE
    # ============================================================

    print()
    print("Loading held-out test dataset...")

    test_set_kwargs = dnnlib.EasyDict(
        class_name="training.dataset.PairedMaskFolderDataset",
        path=TEST_DATA,
        resolution=resolution,
        use_labels=False,
        max_size=None,
        xflip=False,
        pair_aug=False,
        aug_hflip=False,
        aug_vflip=False,
        aug_rot90=False,
    )

    test_set = dnnlib.util.construct_class_by_name(
        **test_set_kwargs
    )

    print(
        "Number of test samples:",
        len(test_set)
    )

    # ============================================================
    # Load every held-out test sample EXACTLY ONCE
    # ============================================================
    #
    # Do NOT use setup_snapshot_image_grid() here.
    #
    # That function is intended for StyleGAN snapshot visualization
    # and may repeat dataset samples to fill a display grid.
    #
    # For quantitative evaluation, we want exactly:
    #
    #     16 held-out pairs
    #     -> 16 generated images
    #     -> 16 SSIM measurements
    #
    # ============================================================

    real_images = []
    test_masks = []

    for idx in range(len(test_set)):

        sample = test_set[idx]

        # PairedMaskFolderDataset returns:
        # image, mask
        real_img, mask = sample

        real_images.append(real_img)
        test_masks.append(mask)


    real_images = np.stack(
        real_images,
        axis=0
    )

    test_masks = np.stack(
        test_masks,
        axis=0
    )

    num_samples = len(real_images)

    print()
    print("Evaluation samples loaded:", num_samples)

    assert num_samples == len(test_set)

    print(
        "Each held-out test pair will be evaluated exactly once."
    )

    # ============================================================
    # Save shared real/mask grids
    # ============================================================

    # Keep each sample once, including datasets whose size is not 16.
    # save_image_grid requires a full rectangular grid; pad only the visualization.
    grid_size = (min(4, num_samples), (num_samples + min(4, num_samples) - 1) // min(4, num_samples))
    def save_padded_grid(images, filename, drange, grid_size):
        missing = grid_size[0] * grid_size[1] - len(images)
        if missing:
            images = np.concatenate([images, np.zeros((missing, *images.shape[1:]), dtype=images.dtype)])
        save_image_grid(images, filename, drange=drange, grid_size=grid_size)
    save_padded_grid(
        real_images,
        os.path.join(
            OUTDIR,
            "test_reals.png"
        ),
        drange=[0, 255],
        grid_size=grid_size,
    )

    save_padded_grid(
        test_masks,
        os.path.join(
            OUTDIR,
            "test_masks.png"
        ),
        drange=[0, 255],
        grid_size=grid_size,
    )


    # ============================================================
    # Create fixed latent vectors ONCE
    # ============================================================
    #
    # Every model therefore receives:
    #
    #   same mask
    #   same z
    #
    # ============================================================

    torch.manual_seed(SEED)

    all_z = torch.randn(
        [num_samples, G_first.z_dim],
        device=device,
    )

    all_masks = torch.from_numpy(
        test_masks
    ).to(
        device=device,
        dtype=torch.float32
    )

    all_masks = all_masks / 255.0


    # We no longer need the first model.
    del G_first
    del network_data

    torch.cuda.empty_cache()


    # ============================================================
    # Store model-level SSIM results
    # ============================================================

    summary_results = []


    # ============================================================
    # Evaluate every model
    # ============================================================

    for model_idx, (model_name, network_path) in enumerate(
        network_paths.items(),
        start=1
    ):

        print()
        print("=" * 70)
        print(
            f"MODEL {model_idx}/{len(network_paths)}: "
            f"{model_name}"
        )
        print("=" * 70)

        model_outdir = os.path.join(
            OUTDIR,
            model_name
        )

        comparison_dir = os.path.join(
            model_outdir,
            "comparisons"
        )

        os.makedirs(
            model_outdir,
            exist_ok=True
        )

        os.makedirs(
            comparison_dir,
            exist_ok=True
        )


        # --------------------------------------------------------
        # Load generator
        # --------------------------------------------------------

        print()
        print("Loading:")
        print(network_path)

        with open(network_path, "rb") as f:
            network_data = legacy.load_network_pkl(f)

        G = (
            network_data["G_ema"]
            .to(device)
            .eval()
            .requires_grad_(False)
        )


        # --------------------------------------------------------
        # Print learned mask alpha values
        # --------------------------------------------------------

        print()
        print("Learned mask-conditioning strengths")
        print("-----------------------------------")

        for idx in sorted(
            G.synthesis.mask_inject_layers
        ):

            alpha_param = getattr(
                G.synthesis,
                f"mask_alpha_{idx}"
            )

            raw_value = alpha_param.item()

            alpha_value = torch.sigmoid(
                alpha_param
            ).item()

            print(
                f"L{idx:02d}: "
                f"raw={raw_value:8.4f}   "
                f"alpha={alpha_value:.4f}"
            )


        # --------------------------------------------------------
        # Generate images
        # --------------------------------------------------------

        print()
        print("Generating images...")

        fake_batches = []

        with torch.no_grad():

            for start in range(
                0,
                num_samples,
                BATCH_GPU
            ):

                end = min(
                    start + BATCH_GPU,
                    num_samples
                )

                z = all_z[start:end]
                mask = all_masks[start:end]

                img = G(
                    z=z,
                    mask=mask,
                    noise_mode="const",
                )

                fake_batches.append(
                    img.cpu()
                )

        fake_images = torch.cat(
            fake_batches,
            dim=0
        ).numpy()

        assert len(fake_images) == num_samples

        print(
            f"Generated {len(fake_images)} images "
            f"for {num_samples} unique test samples."
        )

        # --------------------------------------------------------
        # Save generated-image grid
        # --------------------------------------------------------

        fake_grid_path = os.path.join(
            model_outdir,
            "fake_grid.png"
        )

        save_padded_grid(
            fake_images,
            fake_grid_path,
            drange=[-1, 1],
            grid_size=grid_size,
        )


        # --------------------------------------------------------
        # Calculate SSIM + save comparisons
        # --------------------------------------------------------

        print()
        print("Calculating SSIM...")

        sample_results = []

        header_height = 40

        for idx in range(num_samples):

            mask_uint8 = mask_to_uint8(
                test_masks[idx]
            )

            real_uint8 = real_to_uint8(
                real_images[idx]
            )

            fake_uint8 = fake_to_uint8(
                fake_images[idx]
            )


            # ----------------------------------------------------
            # SSIM
            # ----------------------------------------------------

            sample_ssim = ssim(
                real_uint8,
                fake_uint8,
                data_range=255,
            )

            sample_results.append(
                {
                    "sample": idx,
                    "ssim": float(sample_ssim),
                }
            )


            # ----------------------------------------------------
            # MASK | REAL | FAKE comparison
            # ----------------------------------------------------

            mask_pil = Image.fromarray(
                mask_uint8,
                mode="L"
            )

            real_pil = Image.fromarray(
                real_uint8,
                mode="L"
            )

            fake_pil = Image.fromarray(
                fake_uint8,
                mode="L"
            )

            width = resolution
            height = resolution

            comparison = Image.new(
                "L",
                (
                    width * 3,
                    height + header_height
                ),
                color=0,
            )

            comparison.paste(
                mask_pil,
                (0, header_height)
            )

            comparison.paste(
                real_pil,
                (width, header_height)
            )

            comparison.paste(
                fake_pil,
                (width * 2, header_height)
            )

            draw = ImageDraw.Draw(
                comparison
            )

            draw.text(
                (width // 2 - 20, 12),
                "MASK",
                fill=255,
            )

            draw.text(
                (
                    width + width // 2 - 20,
                    12
                ),
                "REAL",
                fill=255,
            )

            draw.text(
                (
                    2 * width + width // 2 - 35,
                    12
                ),
                "GENERATED",
                fill=255,
            )

            # Show SSIM directly on comparison image.
            draw.text(
                (
                    2 * width + 10,
                    height + header_height - 20
                ),
                f"SSIM: {sample_ssim:.4f}",
                fill=255,
            )

            comparison_path = os.path.join(
                comparison_dir,
                f"sample_{idx:03d}.png"
            )

            comparison.save(
                comparison_path
            )


        # --------------------------------------------------------
        # Model SSIM statistics
        # --------------------------------------------------------

        ssim_values = np.array(
            [
                result["ssim"]
                for result in sample_results
            ],
            dtype=np.float64,
        )

        mean_ssim = float(
            np.mean(ssim_values)
        )

        std_ssim = float(
            np.std(ssim_values)
        )

        min_ssim = float(
            np.min(ssim_values)
        )

        max_ssim = float(
            np.max(ssim_values)
        )

        print()
        print(
            f"Mean SSIM: {mean_ssim:.6f}"
        )

        print(
            f"Std SSIM:  {std_ssim:.6f}"
        )

        print(
            f"Min SSIM:  {min_ssim:.6f}"
        )

        print(
            f"Max SSIM:  {max_ssim:.6f}"
        )


        # --------------------------------------------------------
        # Save per-sample SSIM CSV
        # --------------------------------------------------------

        sample_csv_path = os.path.join(
            model_outdir,
            "ssim_per_sample.csv"
        )

        with open(
            sample_csv_path,
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow(
                [
                    "sample",
                    "ssim",
                ]
            )

            for result in sample_results:

                writer.writerow(
                    [
                        result["sample"],
                        f"{result['ssim']:.8f}",
                    ]
                )


        # --------------------------------------------------------
        # Store summary
        # --------------------------------------------------------

        summary_results.append(
            {
                "model": model_name,
                "mean_ssim": mean_ssim,
                "std_ssim": std_ssim,
                "min_ssim": min_ssim,
                "max_ssim": max_ssim,
            }
        )


        # --------------------------------------------------------
        # Free GPU memory before next model
        # --------------------------------------------------------

        del G
        del network_data
        del fake_images
        del fake_batches

        torch.cuda.empty_cache()


    # ============================================================
    # Save model comparison CSV
    # ============================================================

    summary_csv_path = os.path.join(
        OUTDIR,
        "model_ssim_comparison.csv"
    )

    with open(
        summary_csv_path,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "model",
                "mean_ssim",
                "std_ssim",
                "min_ssim",
                "max_ssim",
            ]
        )

        for result in summary_results:

            writer.writerow(
                [
                    result["model"],
                    f"{result['mean_ssim']:.8f}",
                    f"{result['std_ssim']:.8f}",
                    f"{result['min_ssim']:.8f}",
                    f"{result['max_ssim']:.8f}",
                ]
            )


    # ============================================================
    # Print clean model-wise SSIM comparison
    # ============================================================

    sorted_results = sorted(
        summary_results,
        key=lambda x: x["mean_ssim"],
        reverse=True,
    )

    print()
    print()
    print("=" * 82)
    print("MODEL-WISE SSIM COMPARISON")
    print("=" * 82)

    print(
        f"{'Model':<22}"
        f"{'Mean SSIM':>12}"
        f"{'Std':>12}"
        f"{'Min':>12}"
        f"{'Max':>12}"
    )

    print("-" * 82)

    for result in sorted_results:

        print(
            f"{result['model']:<22}"
            f"{result['mean_ssim']:>12.6f}"
            f"{result['std_ssim']:>12.6f}"
            f"{result['min_ssim']:>12.6f}"
            f"{result['max_ssim']:>12.6f}"
        )

    print("-" * 82)

    print(
        f"Test samples per model: {num_samples}"
    )

if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
