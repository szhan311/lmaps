#!/usr/bin/env python3

import argparse
import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_DATASETS = ("ffhq", "imagenet")


@dataclass(frozen=True)
class LMAPSPreset:
    problem_suffix: str
    anneal_steps: int
    diffusion_steps: int
    gd_steps: int
    lr: float
    thre: float
    rho: float
    exp_name: str = "n_0.05"
    lr_decay: float = 1.0


@dataclass(frozen=True)
class ScientificPreset:
    problem: str
    pretrain: str
    anneal_steps: int
    diffusion_steps: int
    gd_steps: int
    lr: float
    thre: float
    rho: float
    exp_name: str
    extra: tuple[str, ...] = ()
    ids: str | None = None
    lr_decay: float = 1.0


@dataclass(frozen=True)
class SVDPreset:
    problem_suffix: str
    anneal_steps: int
    diffusion_steps: int
    thre: float
    sigma_y: float = 0.05
    exp_template: str = "n_{sigma_y}_{rho}"


IMAGE_PRESETS = {
    "sr": LMAPSPreset("sr", 200, 1, 100, 0.05, 0.15, 20),
    "inpaint-box": LMAPSPreset("inpaint_box", 200, 5, 100, 0.02, 0.5, 50),
    "inpaint-random": LMAPSPreset("inpaint_random", 200, 1, 100, 0.01, 0.22, 100),
    "deblur-gauss": LMAPSPreset("deblur_gauss", 200, 1, 100, 0.01, 0.22, 100),
    "deblur-motion": LMAPSPreset("deblur_motion", 200, 1, 100, 0.01, 0.25, 100),
    "pr": LMAPSPreset("pr", 200, 5, 100, 0.1, 10, 0.3),
    "deblur-nonlinear": LMAPSPreset("deblur_nonlinear", 200, 1, 100, 0.02, 0.05, 1, lr_decay=0.98),
    "hdr": LMAPSPreset("hdr", 200, 1, 100, 0.04, 0.2, 10),
    "jpeg": LMAPSPreset("jpeg", 200, 1, 100, 0.2, 0.5, 5),
    "quant": LMAPSPreset("quant", 200, 1, 20, 0.2, 0.5, 5),
}

SVD_PRESETS = {
    "sr-svd": SVDPreset("sr_svd", 20, 5, 0.15),
    "inpaint-box-svd": SVDPreset("inpaint_box_svd", 200, 5, 0.5, exp_template="n_{sigma_y}"),
    "inpaint-random-svd": SVDPreset("inpaint_random_svd", 200, 5, 0.22, exp_template="n_{sigma_y}"),
}

LIS_PRESETS = {
    "360": ScientificPreset(
        "inv-scatter", "inv-scatter", 200, 1, 50, 1.0, 0.0, 5000, "numRec_360",
        extra=("problem.model.numRec=360",),
    ),
    "180": ScientificPreset(
        "inv-scatter", "inv-scatter", 200, 1, 50, 1.0, 0.0, 10000, "numRec_180",
        extra=("problem.model.numRec=180",),
    ),
    "60": ScientificPreset(
        "inv-scatter", "inv-scatter", 200, 1, 50, 1.0, 0.0, 30000, "numRec_60",
        extra=("problem.model.numRec=60",),
    ),
}

MRI_PRESETS = {
    ("4", "sim"): ScientificPreset(
        "multi-coil-mri-knee-lmdb", "mri-knee-mvue", 200, 1, 100, 0.01, 0.0, 100, "acc_4_sim",
        extra=("problem.model.acceleration_ratio=4", "problem.data.simulated_kspace=true"),
    ),
    ("8", "sim"): ScientificPreset(
        "multi-coil-mri-knee-lmdb", "mri-knee-mvue", 200, 1, 100, 0.01, 0.4, 150, "acc_8_sim",
        extra=("problem.model.acceleration_ratio=8", "problem.data.simulated_kspace=true"),
    ),
    ("4", "raw"): ScientificPreset(
        "multi-coil-mri-knee-lmdb", "mri-knee-mvue", 200, 5, 100, 0.01, 0.4, 150, "acc_4_raw",
        extra=("problem.model.acceleration_ratio=4", "problem.data.simulated_kspace=false"),
    ),
    ("8", "raw"): ScientificPreset(
        "multi-coil-mri-knee-lmdb", "mri-knee-mvue", 200, 5, 100, 0.01, 0.4, 150, "acc_8_raw",
        extra=("problem.model.acceleration_ratio=8", "problem.data.simulated_kspace=false"),
    ),
}

BLACK_HOLE_PRESETS = {
    "1": ScientificPreset(
        "blackhole", "blackhole", 100, 1, 200, 0.01, 0.1, 0.01, "obs_time_ratio_1",
        extra=("problem.model.observation_time_ratio=1",), ids="0-99",
    ),
    "0.1": ScientificPreset(
        "blackhole", "blackhole", 100, 1, 200, 0.005, 0.1, 0.03, "obs_time_ratio_0.1",
        extra=("problem.model.observation_time_ratio=0.1",), ids="0-99",
    ),
    "0.03": ScientificPreset(
        "blackhole", "blackhole", 100, 1, 200, 0.01, 0.05, 0.05, "obs_time_ratio_0.03",
        extra=("problem.model.observation_time_ratio=0.03",), ids="0-99",
    ),
}

FINE_GRAINED_PRESETS = {
    "fwi": ScientificPreset("fwi", "fwi", 100, 5, 20, 0.01, 0.1, 0.01, "fwi"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LMAPS experiment presets.")
    parser.add_argument("task", nargs="?", help="Preset name. Use --list to show options.")
    parser.add_argument("--list", action="store_true", help="List available presets and exit.")
    parser.add_argument("--dataset", default="all", choices=(*IMAGE_DATASETS, "all"), help="Image dataset preset.")
    parser.add_argument("--ids", default="0-99", help="Image/black-hole sample id range.")
    parser.add_argument("--gpu", default=None, help="Optional CUDA_VISIBLE_DEVICES value.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--rho", default="0.05", help="SVD rho value, comma-separated list, or 'sweep'.")
    parser.add_argument("--sigma-y", default=0.05, type=float, help="SVD measurement noise.")
    parser.add_argument("--num-rec", default="all", choices=("360", "180", "60", "all"), help="LIS receiver count.")
    parser.add_argument("--acceleration", default="all", choices=("4", "8", "all"), help="MRI acceleration ratio.")
    parser.add_argument("--measurement", default="raw", choices=("raw", "sim", "all"), help="MRI measurement type.")
    parser.add_argument("--obs-ratio", default="all", choices=("1", "0.1", "0.03", "all"), help="Black-hole observation ratio.")
    args, extra_overrides = parser.parse_known_args()

    if args.list:
        print_presets()
        return 0
    if not args.task:
        parser.error("task is required unless --list is used")

    extra_overrides = trim_override_separator(extra_overrides)
    commands = build_commands(args, extra_overrides)
    env = os.environ.copy()
    env.setdefault("HYDRA_FULL_ERROR", "1")
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu

    for command in commands:
        print(format_command(command, gpu=args.gpu))
        if not args.dry_run:
            subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)
    return 0


def print_presets() -> None:
    print("Image presets:")
    for name in sorted(IMAGE_PRESETS):
        print(f"  {name}")
    print("SVD presets:")
    for name in sorted(SVD_PRESETS):
        print(f"  {name}")
    print("Scientific presets:")
    print("  lis")
    print("  mri")
    print("  black-hole")
    for name in sorted(FINE_GRAINED_PRESETS):
        print(f"  {name}")


def trim_override_separator(overrides: list[str]) -> list[str]:
    if overrides and overrides[0] == "--":
        return overrides[1:]
    return overrides


def build_commands(args: argparse.Namespace, extra_overrides: list[str]) -> list[list[str]]:
    task = args.task
    if task in IMAGE_PRESETS:
        datasets = IMAGE_DATASETS if args.dataset == "all" else (args.dataset,)
        return [image_command(task, dataset, args.ids, extra_overrides) for dataset in datasets]
    if task in SVD_PRESETS:
        datasets = IMAGE_DATASETS if args.dataset == "all" else (args.dataset,)
        rhos = parse_rhos(args.rho)
        return [
            svd_command(task, dataset, rho, args.sigma_y, args.ids, extra_overrides)
            for dataset in datasets
            for rho in rhos
        ]
    if task == "lis":
        num_recs = ("360", "180", "60") if args.num_rec == "all" else (args.num_rec,)
        return [scientific_command(LIS_PRESETS[num_rec], extra_overrides) for num_rec in num_recs]
    if task == "mri":
        accs = ("4", "8") if args.acceleration == "all" else (args.acceleration,)
        measurements = ("raw", "sim") if args.measurement == "all" else (args.measurement,)
        return [scientific_command(MRI_PRESETS[(acc, measurement)], extra_overrides) for acc in accs for measurement in measurements]
    if task == "black-hole":
        obs_ratios = ("1", "0.1", "0.03") if args.obs_ratio == "all" else (args.obs_ratio,)
        commands = []
        for obs_ratio in obs_ratios:
            preset = BLACK_HOLE_PRESETS[obs_ratio]
            if args.ids != "0-99":
                preset = ScientificPreset(
                    preset.problem, preset.pretrain, preset.anneal_steps, preset.diffusion_steps,
                    preset.gd_steps, preset.lr, preset.thre, preset.rho, preset.exp_name,
                    preset.extra, args.ids, preset.lr_decay,
                )
            commands.append(scientific_command(preset, extra_overrides))
        return commands
    if task in FINE_GRAINED_PRESETS:
        return [scientific_command(FINE_GRAINED_PRESETS[task], extra_overrides)]
    raise SystemExit(f"Unknown task: {task}. Use --list to show available presets.")


def image_command(task: str, dataset: str, ids: str, extra_overrides: list[str]) -> list[str]:
    preset = IMAGE_PRESETS[task]
    problem = f"{dataset}256_{preset.problem_suffix}"
    command = base_command("main.py", problem=problem, algorithm="lmaps", pretrain=f"{dataset}256")
    command.extend([
        f"problem.data.id_list={ids}",
        f"algorithm.method.annealing_scheduler_config.num_steps={preset.anneal_steps}",
        f"algorithm.method.diffusion_scheduler_config.num_steps={preset.diffusion_steps}",
        f"algorithm.method.gd_config.num_steps={preset.gd_steps}",
        f"algorithm.method.gd_config.lr={preset.lr}",
        f"algorithm.method.gd_config.thre={preset.thre}",
        f"algorithm.method.gd_config.lr_decay_rate={preset.lr_decay}",
        "algorithm.method.gd_config.boot=0",
        f"algorithm.method.gd_config.rho={preset.rho}",
        f"exp_name={preset.exp_name}",
    ])
    command.extend(extra_overrides)
    return command


def svd_command(task: str, dataset: str, rho: str, sigma_y: float, ids: str, extra_overrides: list[str]) -> list[str]:
    preset = SVD_PRESETS[task]
    sigma_text = format_float(sigma_y)
    exp_name = preset.exp_template.format(sigma_y=sigma_text, rho=rho)
    command = base_command("sample_batch.py", problem=f"{dataset}256_{preset.problem_suffix}", algorithm="lmaps_svd", pretrain=f"{dataset}256")
    command.extend([
        f"problem.model.sigma_noise={sigma_text}",
        f"problem.data.id_list={ids}",
        "batch_size=1",
        f"algorithm.method.lmaps_config.rho={rho}",
        f"algorithm.method.lmaps_config.thre={preset.thre}",
        f"algorithm.method.annealing_scheduler_config.num_steps={preset.anneal_steps}",
        f"algorithm.method.diffusion_scheduler_config.num_steps={preset.diffusion_steps}",
        f"exp_name={exp_name}",
    ])
    command.extend(extra_overrides)
    return command


def scientific_command(preset: ScientificPreset, extra_overrides: list[str]) -> list[str]:
    command = base_command("main.py", problem=preset.problem, algorithm="lmaps", pretrain=preset.pretrain)
    if preset.ids is not None:
        command.append(f"problem.data.id_list={preset.ids}")
    command.extend(preset.extra)
    command.extend([
        f"algorithm.method.annealing_scheduler_config.num_steps={preset.anneal_steps}",
        f"algorithm.method.diffusion_scheduler_config.num_steps={preset.diffusion_steps}",
        f"algorithm.method.gd_config.num_steps={preset.gd_steps}",
        f"algorithm.method.gd_config.lr={preset.lr}",
        f"algorithm.method.gd_config.thre={preset.thre}",
        f"algorithm.method.gd_config.lr_decay_rate={preset.lr_decay}",
        "algorithm.method.gd_config.boot=0",
        f"algorithm.method.gd_config.rho={preset.rho}",
        f"exp_name={preset.exp_name}",
    ])
    command.extend(extra_overrides)
    return command


def base_command(runner: str, problem: str, algorithm: str, pretrain: str) -> list[str]:
    return [
        "python",
        runner,
        f"problem={problem}",
        f"algorithm={algorithm}",
        f"pretrain={pretrain}",
    ]


def parse_rhos(value: str) -> list[str]:
    if value == "sweep":
        return ["0", "0.001", "0.005", "0.01", "0.05", "0.1", "0.5", "1"]
    return [rho.strip() for rho in value.split(",") if rho.strip()]


def format_float(value: float) -> str:
    return f"{value:g}"


def format_command(command: list[str], gpu: str | None = None) -> str:
    prefix = ["HYDRA_FULL_ERROR=1"]
    if gpu is not None:
        prefix.insert(0, f"CUDA_VISIBLE_DEVICES={gpu}")
    return " ".join([*prefix, *(shlex.quote(part) for part in command)])


if __name__ == "__main__":
    raise SystemExit(main())
