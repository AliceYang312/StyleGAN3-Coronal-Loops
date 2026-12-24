# Included paired dataset

The repository owner supplied and authorized public sharing of these files on 2026-12-23. They were copied byte-for-byte from the supplied `data_train_test_gray` folder; no data were synthesized, relabelled, resized, or resplit.

- Training: 136 images and 136 masks.
- Held out: 16 images and 16 masks.
- All files: 512 × 512, 8-bit grayscale PNG (`L`).
- Pairing: identical filename within each split's `images/` and `masks/` folders.
- `manifest.json` lists relative paths, file sizes, and SHA-256 checksums for all 304 PNGs.
- No byte-identical image files were found across the supplied train and test splits. This is an integrity check, not proof of temporal/physical independence or absence of near-duplicates.

The original masks are included. To reproduce the separately recorded graded-r7 settings, run `create_graded_masks.py --radius 7 --sigma 1.5` as shown in the main README. Derived masks are not committed.

The held-out split is also used for previews during training. If those previews inform model selection, treat it as validation; independent final evaluation needs a separate split. No trained weights are included.

Observation identifiers, acquisition times, and a separate dataset license were not provided with the supplied folder; this file does not invent them or extend the upstream code license to the data.
