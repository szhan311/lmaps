#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", ".cache/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", ".cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser


DEFAULT_RHOS = ["0", "0.001", "0.005", "0.01", "0.05", "0.1", "0.5", "1"]
PLAIN_LABEL_FONT_SIZE = 28
MATH_LABEL_FONT_SIZE = 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Concatenate LMAPS reconstructions across rho values into row images."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("exps/inference/ffhq256-sr-svd/LMAPS_svd"),
        help="Root directory that contains LMAPS_svd experiment folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("exps/inference/ffhq256-sr-svd/LMAPS_svd/rho_rows_obs_ref_sigma_0.05"),
        help="Directory to store concatenated row images.",
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=Path("data/test-ffhq"),
        help="Directory that stores reference images.",
    )
    parser.add_argument(
        "--sigma-y",
        default="0.05",
        help="Sigma noise value used in experiment folder names.",
    )
    parser.add_argument(
        "--rhos",
        nargs="+",
        default=DEFAULT_RHOS,
        help="Ordered rho values to concatenate.",
    )
    parser.add_argument(
        "--pattern",
        default="recon_{idx}.png",
        help="Filename pattern inside each imgs directory.",
    )
    parser.add_argument(
        "--observation-pattern",
        default="obs_{idx}.png",
        help="Observation filename pattern inside each imgs directory.",
    )
    parser.add_argument(
        "--reference-pattern",
        default="{idx:05d}.png",
        help="Reference filename pattern inside reference-root.",
    )
    return parser.parse_args()


def get_ids(first_imgs_dir: Path, pattern: str) -> list[int]:
    prefix, suffix = pattern.split("{idx}")
    ids = []
    for path in sorted(first_imgs_dir.glob(f"{prefix}*{suffix}")):
        stem = path.name[len(prefix) : len(path.name) - len(suffix)]
        if stem.isdigit():
            ids.append(int(stem))
    return sorted(ids)


def load_font(font_size: int = PLAIN_LABEL_FONT_SIZE) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        return ImageFont.load_default()


def render_plain_label(label: str, font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> Image.Image:
    probe = Image.new("RGBA", (1, 1), (255, 255, 255, 0))
    draw = ImageDraw.Draw(probe)
    bbox = draw.textbbox((0, 0), label, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    image = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    draw.text((-bbox[0], -bbox[1]), label, fill=(0, 0, 0, 255), font=font)
    return image


def render_math_label(label: str, fontsize: int = MATH_LABEL_FONT_SIZE, dpi: int = 200) -> Image.Image:
    parser = MathTextParser("agg")
    parsed = parser.parse(label, dpi=dpi, prop=FontProperties(size=fontsize))
    alpha = np.array(parsed.image)
    rgba = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha
    return Image.fromarray(rgba, mode="RGBA")


def render_label(
    label: str, font: ImageFont.ImageFont | ImageFont.FreeTypeFont
) -> Image.Image:
    if "$" in label:
        return render_math_label(label)
    return render_plain_label(label, font)


def load_and_resize(path: Path, target_size: tuple[int, int] | None = None) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if target_size is not None and image.size != target_size:
        image = image.resize(target_size, Image.Resampling.LANCZOS)
    return image


def get_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def build_row_image(image_paths: list[Path], labels: list[str]) -> Image.Image:
    font = load_font()
    label_images = [render_label(label, font) for label in labels]
    base_index = 1 if len(image_paths) > 1 else 0
    target_size = get_image_size(image_paths[base_index])
    images = []
    try:
        images.extend(load_and_resize(path, target_size) for path in image_paths)

        img_w = images[0].width
        img_h = images[0].height
        header_h = max(label.height for label in label_images) + 12
        canvas = Image.new("RGB", (img_w * len(images), img_h + header_h), "white")

        for col, (img, label_img) in enumerate(zip(images, label_images)):
            x = col * img_w
            canvas.paste(img, (x, header_h))
            text_x = x + (img_w - label_img.width) // 2
            text_y = max(0, (header_h - label_img.height) // 2)
            canvas.paste(label_img, (text_x, text_y), label_img)

        return canvas
    finally:
        for img in images:
            img.close()
        for label_img in label_images:
            label_img.close()


def main() -> None:
    args = parse_args()

    exp_dirs = [args.input_root / f"n_{args.sigma_y}_{rho}" / "imgs" for rho in args.rhos]
    missing_dirs = [str(path) for path in exp_dirs if not path.is_dir()]
    if missing_dirs:
        raise FileNotFoundError(f"Missing experiment directories: {missing_dirs}")

    ids = get_ids(exp_dirs[0], args.pattern)
    if not ids:
        raise FileNotFoundError(f"No images found in {exp_dirs[0]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels = ["Observation"] + [rf"$\rho$={rho}" for rho in args.rhos] + ["Reference"]

    for idx in ids:
        image_paths = []
        observation_path = exp_dirs[0] / args.observation_pattern.format(idx=idx)
        if not observation_path.is_file():
            raise FileNotFoundError(f"Missing image: {observation_path}")
        image_paths.append(observation_path)

        for imgs_dir in exp_dirs:
            image_path = imgs_dir / args.pattern.format(idx=idx)
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing image: {image_path}")
            image_paths.append(image_path)

        reference_path = args.reference_root / args.reference_pattern.format(idx=idx)
        if not reference_path.is_file():
            raise FileNotFoundError(f"Missing image: {reference_path}")
        image_paths.append(reference_path)

        row_image = build_row_image(image_paths, labels)
        output_path = args.output_dir / f"recon_{idx:03d}_rho_row.png"
        row_image.save(output_path)

    print(f"Saved {len(ids)} row images to {args.output_dir}")


if __name__ == "__main__":
    main()
