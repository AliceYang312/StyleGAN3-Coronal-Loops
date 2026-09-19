import os
import hashlib
from collections import defaultdict
from PIL import Image
import numpy as np


def pixel_hash(path):

    img = Image.open(path).convert("L")

    pixels = np.asarray(img)

    h = hashlib.sha256()
    h.update(pixels.tobytes())

    return h.hexdigest()

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

DATA_ROOT = (
    "/home/xingyy/Desktop/GAN/stylegan3/"
    "StyleGAN3_CD/data_train_test_gray"
)

TRAIN_DIR = os.path.join(DATA_ROOT, "train")
TEST_DIR = os.path.join(DATA_ROOT, "test")

# Change these only if your folder names differ.
TRAIN_IMAGES = os.path.join(TRAIN_DIR, "images")
TRAIN_MASKS  = os.path.join(TRAIN_DIR, "masks")

TEST_IMAGES = os.path.join(TEST_DIR, "images")
TEST_MASKS  = os.path.join(TEST_DIR, "masks")


# ------------------------------------------------------------
# Compute SHA-256 from actual file contents
# ------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


# ------------------------------------------------------------
# Get all files recursively
# ------------------------------------------------------------

def get_files(folder):

    files = []

    for root, _, filenames in os.walk(folder):

        for filename in filenames:

            if filename.lower().endswith(
                (".png", ".jpg", ".jpeg", ".tif", ".tiff")
            ):
                files.append(
                    os.path.join(root, filename)
                )

    return sorted(files)


# ------------------------------------------------------------
# Build hash dictionary
# ------------------------------------------------------------

def build_hash_map(folder, hash_function):

    result = defaultdict(list)

    for path in get_files(folder):

        file_hash = hash_function(path)

        result[file_hash].append(path)

    return result

# ------------------------------------------------------------
# Compare two datasets
# ------------------------------------------------------------

def compare_sets(name, train_folder, test_folder, hash_function):

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    train_hashes = build_hash_map(
        train_folder,
        hash_function
    )

    test_hashes = build_hash_map(
        test_folder,
        hash_function
    )

    train_files = get_files(train_folder)
    test_files = get_files(test_folder)

    print(f"Training files: {len(train_files)}")
    print(f"Test files:     {len(test_files)}")

    overlap = set(train_hashes.keys()) & set(test_hashes.keys())

    if len(overlap) == 0:

        print()
        print("PASS")
        print("No overlap detected.")

    else:

        print()
        print("FAIL")
        print(
            f"Found {len(overlap)} overlapping contents."
        )

        for h in sorted(overlap):

            print()
            print("Hash:", h)

            print("Training:")
            for path in train_hashes[h]:
                print("   ", path)

            print("Test:")
            for path in test_hashes[h]:
                print("   ", path)

    return len(overlap)

# ------------------------------------------------------------
# Run audit
# ------------------------------------------------------------

print()
print("DATA LEAKAGE AUDIT")
print("==================")


# ------------------------------------------------------------
# 1. Exact file-content comparison
# ------------------------------------------------------------

image_file_overlap = compare_sets(
    "IMAGE FILE SHA-256 CHECK",
    TRAIN_IMAGES,
    TEST_IMAGES,
    sha256_file,
)

mask_file_overlap = compare_sets(
    "MASK FILE SHA-256 CHECK",
    TRAIN_MASKS,
    TEST_MASKS,
    sha256_file,
)


# ------------------------------------------------------------
# 2. Decoded pixel-content comparison
# ------------------------------------------------------------

image_pixel_overlap = compare_sets(
    "IMAGE PIXEL-CONTENT CHECK",
    TRAIN_IMAGES,
    TEST_IMAGES,
    pixel_hash,
)

mask_pixel_overlap = compare_sets(
    "MASK PIXEL-CONTENT CHECK",
    TRAIN_MASKS,
    TEST_MASKS,
    pixel_hash,
)


# ------------------------------------------------------------
# Final result
# ------------------------------------------------------------

print()
print("=" * 70)
print("FINAL RESULT")
print("=" * 70)

total_overlap = (
    image_file_overlap
    + mask_file_overlap
    + image_pixel_overlap
    + mask_pixel_overlap
)

if total_overlap == 0:

    print("PASS")
    print("No train/test overlap detected.")
    print()
    print("Verified:")
    print("  - No identical image files")
    print("  - No identical mask files")
    print("  - No identical decoded image pixels")
    print("  - No identical decoded mask pixels")

else:

    print("FAIL")
    print("Train/test overlap was detected.")