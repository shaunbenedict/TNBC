import openslide
from pathlib import Path
from PIL import Image

slide = openslide.OpenSlide("file.svs")

print(slide.level_count)  # pyramid levels
print(slide.dimensions)   # full resolution

patch_size = 2000

width, height = slide.dimensions

if width < patch_size or height < patch_size:
	raise ValueError(
		f"Slide is too small for {patch_size}x{patch_size} patches: {(width, height)}"
	)

# Tile the whole slide with non-overlapping 2000x2000 patches.
x_positions = list(range(0, width, patch_size))
y_positions = list(range(0, height, patch_size))
total_patches = len(x_positions) * len(y_positions)

output_dir = Path("output/patches_2000")
output_dir.mkdir(parents=True, exist_ok=True)

print(f"Tiling into {total_patches} patches...")

idx = 0
for row, y in enumerate(y_positions):
	for col, x in enumerate(x_positions):
		idx += 1

		# Right/bottom edge tiles can be smaller than patch_size.
		read_w = min(patch_size, width - x)
		read_h = min(patch_size, height - y)
		region = slide.read_region((x, y), 0, (read_w, read_h)).convert("RGB")

		if read_w != patch_size or read_h != patch_size:
			canvas = Image.new("RGB", (patch_size, patch_size), (255, 255, 255))
			canvas.paste(region, (0, 0))
			patch = canvas
		else:
			patch = region

		out_path = output_dir / f"patch_r{row:03d}_c{col:03d}_x{x}_y{y}.png"
		patch.save(out_path)

		if idx % 100 == 0 or idx == total_patches:
			print(f"Saved {idx}/{total_patches} patches")

slide.close()