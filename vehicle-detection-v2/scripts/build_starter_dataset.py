from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a starter training dataset from the official demo images."
    )
    parser.add_argument(
        "--source-dir",
        default="data/demo/train",
        help="Directory containing the demo class folders.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/train",
        help="Directory where the generated starter dataset will be written.",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=120,
        help="Number of generated images per class.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Output image size in pixels.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for repeatable generation.",
    )
    return parser.parse_args()


def load_sources(source_dir: Path) -> dict[str, list[Image.Image]]:
    if not source_dir.exists():
        raise FileNotFoundError(f"Source demo dataset not found: {source_dir}")

    sources: dict[str, list[Image.Image]] = {}
    for class_dir in sorted(path for path in source_dir.iterdir() if path.is_dir()):
        images = [Image.open(path).convert("RGB") for path in sorted(class_dir.glob("*"))]
        if images:
            sources[class_dir.name] = images

    if not sources:
        raise RuntimeError(f"No source images found under: {source_dir}")
    return sources


def random_crop(image: Image.Image, rng: random.Random) -> Image.Image:
    width, height = image.size
    crop_scale = rng.uniform(0.82, 1.0)
    crop_width = max(1, int(width * crop_scale))
    crop_height = max(1, int(height * crop_scale))
    left = rng.randint(0, max(width - crop_width, 0))
    top = rng.randint(0, max(height - crop_height, 0))
    return image.crop((left, top, left + crop_width, top + crop_height))


def add_noise(image: Image.Image, rng: random.Random) -> Image.Image:
    array = np.asarray(image).astype(np.int16)
    noise = np.random.default_rng(rng.randint(0, 10_000_000)).normal(0, 8, array.shape)
    noisy = np.clip(array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def augment_image(image: Image.Image, output_size: int, rng: random.Random) -> Image.Image:
    result = image.copy()

    if rng.random() < 0.5:
        result = result.transpose(Image.FLIP_LEFT_RIGHT)

    result = random_crop(result, rng)
    result = result.resize((output_size, output_size), Image.Resampling.LANCZOS)

    rotation = rng.uniform(-14, 14)
    result = result.rotate(rotation, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))

    brightness = ImageEnhance.Brightness(result)
    result = brightness.enhance(rng.uniform(0.8, 1.2))

    contrast = ImageEnhance.Contrast(result)
    result = contrast.enhance(rng.uniform(0.8, 1.25))

    color = ImageEnhance.Color(result)
    result = color.enhance(rng.uniform(0.85, 1.2))

    if rng.random() < 0.3:
        result = result.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 1.2)))
    if rng.random() < 0.35:
        result = result.filter(ImageFilter.SHARPEN)
    if rng.random() < 0.4:
        result = add_noise(result, rng)

    return result


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_dataset(
    source_dir: Path,
    output_dir: Path,
    per_class: int,
    image_size: int,
    seed: int,
) -> None:
    rng = random.Random(seed)
    sources = load_sources(source_dir)

    ensure_directory(output_dir)
    manifest_lines = [
        "starter_dataset=true",
        f"source_dir={source_dir.as_posix()}",
        f"per_class={per_class}",
        f"image_size={image_size}",
        f"seed={seed}",
    ]

    for label, base_images in sources.items():
        class_dir = output_dir / label
        ensure_directory(class_dir)

        for index in range(per_class):
            base_image = base_images[index % len(base_images)]
            augmented = augment_image(base_image, image_size, rng)
            filename = class_dir / f"{label}_{index + 1:04d}.jpg"
            augmented.save(filename, quality=95)

        manifest_lines.append(f"{label}={per_class}")
        print(f"Created {per_class} images for class '{label}'")

    (output_dir / "_starter_dataset_info.txt").write_text(
        "\n".join(manifest_lines) + "\n",
        encoding="utf-8",
    )
    print(f"\nStarter dataset ready in {output_dir}")


def main() -> None:
    args = parse_args()
    build_dataset(
        source_dir=Path(args.source_dir),
        output_dir=Path(args.output_dir),
        per_class=args.per_class,
        image_size=args.image_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
