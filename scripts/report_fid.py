#!/usr/bin/env python3

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from piq import FID
from torch.utils.data import DataLoader, Dataset
from torchvision.models import Inception_V3_Weights, inception_v3

RECON_PATTERN = re.compile(r"^recon_(\d+)\.png$")
REF_EXTENSIONS = (".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".JPEG")
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REF_ROOTS = {
    "ffhq": [Path("data/test-ffhq")],
    "imagenet": [Path("data/test-imagenet")],
}


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[Path], resolution: tuple[int, int] | None = None):
        self.paths = paths
        self.resolution = resolution

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.paths[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            image_array = np.array(image, dtype=np.uint8, copy=True)
        tensor = torch.from_numpy(image_array).permute(2, 0, 1).to(torch.float32)
        tensor = tensor / 127.5 - 1.0
        if self.resolution is not None and tuple(tensor.shape[1:]) != self.resolution:
            tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=self.resolution,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        return tensor


def parse_args():
    parser = argparse.ArgumentParser(
        description="Report FID for imgs/recon_*.png under an experiment directory."
    )
    parser.add_argument(
        "exp_dir",
        type=Path,
        help="Experiment directory, e.g. exps/inference/ffhq256-sr/LMAPS/n_0.05/",
    )
    parser.add_argument(
        "--dataset",
        choices=["auto", "ffhq", "imagenet"],
        default="auto",
        help="Reference dataset to use. Defaults to auto-inference from exp_dir.",
    )
    parser.add_argument(
        "--ref-root",
        type=Path,
        default=None,
        help="Optional reference image folder. Overrides dataset defaults.",
    )
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device for Inception feature extraction. Defaults to cuda if available.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional report path. Defaults to <exp_dir>/fid.txt.",
    )
    return parser.parse_args()


def infer_dataset(exp_dir: Path) -> str:
    exp_dir_str = str(exp_dir).lower()
    if "ffhq" in exp_dir_str:
        return "ffhq"
    if "imagenet" in exp_dir_str:
        return "imagenet"
    raise ValueError(
        "Cannot infer dataset from exp_dir. Please pass --dataset ffhq or --dataset imagenet."
    )


def resolve_ref_root(dataset: str, ref_root: Path | None) -> Path:
    if ref_root is not None:
        ref_root = ref_root.expanduser()
        ref_path = resolve_repo_path(ref_root)
        if not ref_path.is_dir():
            raise FileNotFoundError(f"Reference folder not found: {display_path(ref_root)}")
        return ref_path

    for candidate in DEFAULT_REF_ROOTS[dataset]:
        ref_path = resolve_repo_path(candidate)
        if ref_path.is_dir():
            return ref_path

    candidates = ", ".join(str(path) for path in DEFAULT_REF_ROOTS[dataset])
    raise FileNotFoundError(
        f"Could not find a reference folder for dataset '{dataset}'. Tried: {candidates}"
    )


def resolve_repo_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def display_path(path: Path) -> str:
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def resolve_device(device: str | None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_ref_image(ref_root: Path, sample_id: int) -> Path:
    stem = f"{sample_id:05d}"
    for extension in REF_EXTENSIONS:
        candidate = ref_root / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Reference image not found for sample {sample_id}: {ref_root}/{stem}.*")


def collect_recon_paths(img_dir: Path) -> dict[int, Path]:
    recon_paths = {}
    for path in sorted(img_dir.glob("recon_*.png")):
        match = RECON_PATTERN.match(path.name)
        if match is None:
            continue
        sample_id = int(match.group(1))
        recon_paths[sample_id] = path
    return recon_paths


def validate_recon_ids(recon_paths: dict[int, Path], num_samples: int, img_dir: Path):
    expected_ids = list(range(num_samples))
    missing_ids = [sample_id for sample_id in expected_ids if sample_id not in recon_paths]
    extra_ids = sorted(sample_id for sample_id in recon_paths if sample_id >= num_samples)
    if missing_ids or extra_ids or len(recon_paths) < num_samples:
        raise ValueError(
            f"Expected recon_0.png to recon_{num_samples - 1}.png under {img_dir}, "
            f"but found {len(recon_paths)} files. Missing ids: {missing_ids[:10]}; "
            f"extra ids: {extra_ids[:10]}"
        )


def preprocess(images: torch.Tensor) -> torch.Tensor:
    images = F.interpolate(images, size=(299, 299), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
    images = images * 0.5 + 0.5
    images = (images - mean) / std
    return images.float()


def build_inception(device: str) -> torch.nn.Module:
    try:
        model = inception_v3(weights=Inception_V3_Weights.DEFAULT)
    except Exception:
        model = inception_v3(pretrained=True)
    model.fc = torch.nn.Identity()
    model.to(device)
    model.eval()
    return model


def get_features(loader: DataLoader, model: torch.nn.Module, device: str) -> torch.Tensor:
    features = []
    for images in loader:
        images = preprocess(images)
        with torch.no_grad():
            images = images.to(device)
            output = model(images)
            if hasattr(output, "logits"):
                output = output.logits
            elif isinstance(output, (tuple, list)):
                output = output[0]
            features.append(output.cpu())
    return torch.cat(features, dim=0)


def calculate_fid(real_loader: DataLoader, generated_loader: DataLoader, device: str = "cuda") -> torch.Tensor:
    model = build_inception(device)
    real_features = get_features(real_loader, model, device)
    gen_features = get_features(generated_loader, model, device)
    fid = FID()
    return fid.compute_metric(real_features, gen_features)


def build_loaders(exp_dir: Path, ref_root: Path, num_samples: int, batch_size: int, num_workers: int, device: str):
    img_dir = exp_dir / "imgs"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Image folder not found: {img_dir}")

    recon_paths = collect_recon_paths(img_dir)
    validate_recon_ids(recon_paths, num_samples, img_dir)

    fake_paths = [recon_paths[sample_id] for sample_id in range(num_samples)]
    real_paths = [resolve_ref_image(ref_root, sample_id) for sample_id in range(num_samples)]

    fake_dataset = ImagePathDataset(fake_paths)
    fake_resolution = tuple(fake_dataset[0].shape[1:])
    real_dataset = ImagePathDataset(real_paths, resolution=fake_resolution)

    pin_memory = device.startswith("cuda")
    real_loader = DataLoader(real_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    fake_loader = DataLoader(fake_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return real_loader, fake_loader


def write_report(report_path: Path, lines: list[str]):
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    exp_dir = args.exp_dir.expanduser()
    dataset = infer_dataset(exp_dir) if args.dataset == "auto" else args.dataset
    ref_root = resolve_ref_root(dataset, args.ref_root)
    device = resolve_device(args.device)
    output_path = args.output.expanduser() if args.output else exp_dir / "fid.txt"

    real_loader, fake_loader = build_loaders(
        exp_dir=exp_dir,
        ref_root=ref_root,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )

    with torch.no_grad():
        fid = calculate_fid(real_loader, fake_loader, device=device)

    fid_value = fid.item() if isinstance(fid, torch.Tensor) else float(fid)
    report_lines = [
        f"exp_dir: {display_path(exp_dir)}",
        f"dataset: {dataset}",
        f"ref_root: {display_path(ref_root)}",
        f"num_samples: {args.num_samples}",
        f"batch_size: {args.batch_size}",
        f"device: {device}",
        f"fid: {fid_value:.6f}",
    ]

    print("\n".join(report_lines))
    write_report(output_path, report_lines)
    print(f"saved_report: {display_path(output_path)}")


if __name__ == "__main__":
    main()
