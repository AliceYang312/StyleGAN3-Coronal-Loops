import os
import pickle
import numpy as np
import torch

from PIL import Image, ImageDraw

import dnnlib
import legacy

from training.training_loop import (
    setup_snapshot_image_grid,
    save_image_grid,
)

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

NETWORK_PKL = "/home/xingyy/Desktop/GAN/stylegan3/StyleGAN3_CD/training-runs/00034-stylegan3-t-train-gpus1-batch4-gamma8-cutoff-L9-L11-x1.05-graded-r7-sigma1.5/network-snapshot-000100.pkl"

TEST_DATA = "/home/xingyy/Desktop/GAN/stylegan3/StyleGAN3_CD/data_graded_mask_r7_sigma1.5/test"

OUTDIR = "/home/xingyy/Desktop/GAN/stylegan3/StyleGAN3_CD/test_from_models"

COMPARISON_DIR = os.path.join(
    OUTDIR,
    "graded_r7_sigma1.5_L9_11_1.05"
)

BATCH_GPU = 4
SEED = 0

# ------------------------------------------------------------

device = torch.device("cuda")

os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(COMPARISON_DIR, exist_ok=True)

# ------------------------------------------------------------
# Load trained generator
# ------------------------------------------------------------

print("Loading network...")

with open(NETWORK_PKL, "rb") as f:
    network_data = legacy.load_network_pkl(f)

G = network_data["G_ema"].to(device).eval().requires_grad_(False)

print("Loaded G_ema.")
print("Resolution:", G.img_resolution)
print("Channels:", G.img_channels)

# ------------------------------------------------------------
# Print learned alpha values
# ------------------------------------------------------------

print()
print("Learned mask-conditioning strengths")
print("-----------------------------------")

for idx in sorted(G.synthesis.mask_inject_layers):

    alpha_param = getattr(
        G.synthesis,
        f"mask_alpha_{idx}"
    )

    raw_value = alpha_param.item()
    alpha_value = torch.sigmoid(alpha_param).item()

    print(
        f"L{idx:02d}: "
        f"raw = {raw_value:8.4f}   "
        f"alpha = {alpha_value:.4f}"
    )

print()

# ------------------------------------------------------------
# Load held-out TEST dataset
# ------------------------------------------------------------

print("Loading test dataset...")

test_set_kwargs = dnnlib.EasyDict(
    class_name="training.dataset.PairedMaskFolderDataset",
    path=TEST_DATA,
    resolution=G.img_resolution,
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

print("Number of test samples:", len(test_set))

# ------------------------------------------------------------
# Build fixed test grid
# ------------------------------------------------------------

grid_size, real_images, test_masks = setup_snapshot_image_grid(
    training_set=test_set,
    random_seed=SEED,
)

print("Number of samples in snapshot grid:", len(real_images))

save_image_grid(
    real_images,
    os.path.join(OUTDIR, "test_reals.png"),
    drange=[0, 255],
    grid_size=grid_size,
)

save_image_grid(
    test_masks,
    os.path.join(OUTDIR, "test_masks.png"),
    drange=[0, 255],
    grid_size=grid_size,
)

# ------------------------------------------------------------
# Generate fake images
# ------------------------------------------------------------

torch.manual_seed(SEED)

grid_z = torch.randn(
    [test_masks.shape[0], G.z_dim],
    device=device,
).split(BATCH_GPU)

grid_mask = torch.from_numpy(test_masks).to(
    device=device,
    dtype=torch.float32,
)

grid_mask = (grid_mask / 255.0).split(BATCH_GPU)

print("Generating fake images using TEST masks...")

fake_images = []

with torch.no_grad():

    for z, mask in zip(grid_z, grid_mask):

        img = G(
            z=z,
            mask=mask,
            noise_mode="const",
        )

        fake_images.append(img.cpu())

fake_images = torch.cat(fake_images).numpy()

# ------------------------------------------------------------
# Save original fake-image grid
# ------------------------------------------------------------

fake_grid_path = os.path.join(
    OUTDIR,
    "graded_r7_sigma1.5_L9_11_1.05.png"
)

save_image_grid(
    fake_images,
    fake_grid_path,
    drange=[-1, 1],
    grid_size=grid_size,
)

# ------------------------------------------------------------
# Helper functions for paired visualization
# ------------------------------------------------------------

def real_to_uint8(img):
    """
    Convert real image from dataset format to H x W uint8.
    Expected range: [0, 255].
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
    Convert test mask to H x W uint8.
    Expected range: [0, 255].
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

    img = (
        img * 127.5 + 128
    )

    return np.clip(
        img,
        0,
        255
    ).astype(np.uint8)


# ------------------------------------------------------------
# Save MASK | REAL | FAKE for each test example
# ------------------------------------------------------------

print()
print("Saving paired MASK | REAL | FAKE comparisons...")

header_height = 40

for idx in range(len(real_images)):

    mask_uint8 = mask_to_uint8(
        test_masks[idx]
    )

    real_uint8 = real_to_uint8(
        real_images[idx]
    )

    fake_uint8 = fake_to_uint8(
        fake_images[idx]
    )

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

    width = G.img_resolution
    height = G.img_resolution

    # --------------------------------------------------------
    # Create 3-panel image
    # --------------------------------------------------------

    comparison = Image.new(
        "L",
        (
            width * 3,
            height + header_height
        ),
        color=0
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

    # --------------------------------------------------------
    # Add labels
    # --------------------------------------------------------

    draw = ImageDraw.Draw(comparison)

    draw.text(
        (width // 2 - 20, 12),
        "MASK",
        fill=255
    )

    draw.text(
        (width + width // 2 - 20, 12),
        "REAL",
        fill=255
    )

    draw.text(
        (2 * width + width // 2 - 20, 12),
        "FAKE",
        fill=255
    )

    # --------------------------------------------------------
    # Save comparison
    # --------------------------------------------------------

    comparison_path = os.path.join(
        COMPARISON_DIR,
        f"sample_{idx:03d}.png"
    )

    comparison.save(
        comparison_path
    )

# ------------------------------------------------------------
# Done
# ------------------------------------------------------------

print()
print("Done.")

print("Saved real grid:")
print(
    os.path.join(
        OUTDIR,
        "test_reals.png"
    )
)

print("Saved mask grid:")
print(
    os.path.join(
        OUTDIR,
        "test_masks.png"
    )
)

print("Saved fake grid:")
print(fake_grid_path)

print("Saved paired comparisons:")
print(COMPARISON_DIR)