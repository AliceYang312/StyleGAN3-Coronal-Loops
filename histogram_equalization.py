from PIL import Image, ImageOps

# Load generated fake-image grid as grayscale.
img = Image.open("test_from_models/hierarchical_encoder_test_fakes.png").convert("L")

# Apply histogram equalization.
img_equalized = ImageOps.equalize(img)

# Save the enhanced image.
output_path = "test_from_models/hierarchical_encoder_test_fakes_hist_equalized.png"
img_equalized.save(output_path)

print(f"Saved: {output_path}")