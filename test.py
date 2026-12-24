"""Generate one EMA sample per held-out mask and save MASK | REAL | FAKE panels."""

import argparse
import math
from pathlib import Path
import sys

from local_utils import validate_split, write_json


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def save_grid(images, path, columns=4):
    from PIL import Image

    width, height = images[0].size
    columns = min(columns, len(images))
    grid = Image.new("L", (columns * width, math.ceil(len(images) / columns) * height))
    for i, image in enumerate(images):
        grid.paste(image, ((i % columns) * width, (i // columns) * height))
    grid.save(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--network", required=True, type=Path, help="Trusted local network-snapshot-*.pkl")
    p.add_argument("--test-data", required=True, type=Path, help="Split containing images/ and masks/")
    p.add_argument("--outdir", required=True, type=Path, help="New or empty output directory")
    p.add_argument("--batch-gpu", type=positive_int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-samples", type=positive_int, help="Limit to the first N sorted pairs (smoke tests)")
    args = p.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        p.error("--seed must be in [0, 2**32)")
    network = args.network.expanduser().resolve()
    outdir = args.outdir.expanduser().resolve()
    if not network.is_file():
        p.error(f"Checkpoint does not exist: {network}")
    if outdir.exists() and (not outdir.is_dir() or any(outdir.iterdir())):
        p.error(f"Output must be new or empty: {outdir}")
    info = validate_split(args.test_data)

    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    import legacy
    from training.dataset import PairedMaskFolderDataset

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; inference requires NVIDIA CUDA in this workflow.")
    device = torch.device("cuda")
    print(f"Loading G_ema from {network}")
    with network.open("rb") as file:
        # Pickles can execute code. Use checkpoints you created or otherwise trust.
        generator = legacy.load_network_pkl(file)["G_ema"].to(device).eval().requires_grad_(False)
    if generator.img_resolution != info["resolution"] or generator.img_channels != 1:
        raise ValueError("Checkpoint resolution/channels do not match the grayscale test dataset")
    for idx in sorted(generator.synthesis.mask_inject_layers):
        alpha = getattr(generator.synthesis, f"mask_alpha_{idx}")
        print(f"L{idx:02d}: raw={alpha.item():.4f} alpha={torch.sigmoid(alpha).item():.4f}")
    dataset = PairedMaskFolderDataset(path=info["path"], resolution=info["resolution"],
                                     use_labels=False, xflip=False, pair_aug=False)
    count = min(len(dataset), args.max_samples or len(dataset))
    # CPU RNG gives a fixed latent for each sorted pair regardless of GPU batch size.
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    latents = torch.randn(count, generator.z_dim, generator=rng)
    torch.manual_seed(args.seed)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "comparisons").mkdir()
    (outdir / "generated").mkdir()
    grids = {"masks": [], "reals": [], "fakes": []}
    records = []
    with torch.no_grad():
        for start in range(0, count, args.batch_gpu):
            indices = range(start, min(start + args.batch_gpu, count))
            pairs = [dataset[i] for i in indices]
            masks = torch.from_numpy(np.stack([pair[1] for pair in pairs])).to(device, torch.float32) / 255
            fakes = generator(z=latents[start:start + len(pairs)].to(device), mask=masks, noise_mode="const")
            if not torch.isfinite(fakes).all():
                raise RuntimeError("Generator produced non-finite pixels")
            fakes = (fakes.cpu().numpy() * 127.5 + 128).clip(0, 255).astype(np.uint8)
            for i, (real, mask), fake in zip(indices, pairs, fakes):
                panels = [Image.fromarray(array[0]) for array in (mask, real, fake)]
                for key, panel in zip(grids, panels):
                    grids[key].append(panel)
                width = info["resolution"]
                comparison = Image.new("L", (3 * width, width + 40))
                draw = ImageDraw.Draw(comparison)
                for j, (label, panel) in enumerate(zip(("MASK", "REAL", "FAKE"), panels)):
                    comparison.paste(panel, (j * width, 40))
                    draw.text((j * width + 8, 12), label, fill=255)
                name = f"sample_{i:04d}.png"
                panels[2].save(outdir / "generated" / name)
                comparison.save(outdir / "comparisons" / name)
                records.append({"index": i, "source": info["filenames"][i], "output": name})
    for key, panels in grids.items():
        save_grid(panels, outdir / f"test_{key}.png")
    np.save(outdir / "latents.npy", latents.numpy())
    write_json(outdir / "test_options.json", {
        "network": str(network), "test_data": info["path"], "seed": args.seed,
        "batch_gpu": args.batch_gpu, "samples": records,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "evaluation": "visual generation only; no FID/KID or scientific quality claim",
    })
    print(f"Generated {count} distinct test pairs: {outdir}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
