# LMAPS: Local MAP Sampling

This repository contains the implementation for **Local MAP Sampling (LMAPS)**, an inference framework for solving inverse problems with diffusion priors.

LMAPS targets accurate point reconstruction rather than exact posterior sampling. At each reverse diffusion step, it solves a local maximum-a-posteriori subproblem in clean-signal space, balancing the diffusion prior around the denoised estimate with measurement consistency. This gives a principled MAP-oriented view of optimization-based diffusion inverse-problem solvers while retaining the modular problem, prior, and evaluator structure inherited from InverseBench.

![LMAPS overview](assets/teaser.png)

## Repository Status

The codebase is based on the official [InverseBench](https://github.com/devzhk/InverseBench) framework and keeps its Hydra-driven abstractions for forward operators, diffusion priors, algorithms, and evaluators. The LMAPS-specific additions are:

- `algo/lmaps.py`: gradient-based LMAPS for general differentiable or surrogate-gradient inverse problems.
- `algo/lmaps_svd.py`: SVD/closed-form LMAPS update for supported linear image inverse problems.
- `configs/algorithm/lmaps.yaml` and `configs/algorithm/lmaps_svd.yaml`: default LMAPS algorithm configs.
- `cmds/*.sh`: experiment entry points used for image restoration and scientific inverse problems.
- `scripts/report_fid.py`: FID reporting for generated image restorations.

The implementation follows the paper draft **Local MAP Sampling for Diffusion Models**.

## Method Summary

LMAPS runs an annealed reverse diffusion process. For each noise level:

1. Denoise the current latent state with the pretrained diffusion prior to obtain an estimate of the clean signal.
2. Solve a local MAP objective that combines a local diffusion-prior term and a measurement-consistency term.
3. Inject diffusion noise and continue to the next noise level.

The paper analyzes how this differs from DPS-style posterior sampling and from global MAP estimation. Empirically, LMAPS is evaluated on image restoration tasks including super-resolution, deblurring, inpainting, phase retrieval, HDR, JPEG restoration, and quantization, plus scientific inverse problems from InverseBench such as linear inverse scattering, CS-MRI, and black hole imaging.

## Installation

Large runtime assets are intentionally excluded from the repository: datasets, checkpoints, caches, notebooks, and experiment outputs. Place them under the expected local paths before running experiments:

- `./checkpoints`
- `./data`
- `./exps`
- `./cache`

Environment setup is defined in `env.sh` and `env.yaml`. The quick setup is:

```bash
bash env.sh
conda activate lmaps
```

The main dependencies are PyTorch, torchvision, Hydra, piq, lmdb, wandb, devito, dask, h5py, sigpy, ehtim, and pynfft. Some scientific tasks have stricter dependency requirements inherited from InverseBench; for example, black hole imaging uses `pynfft` and is most reliable with NumPy 1.x.

## Running LMAPS

The default config runs FFHQ super-resolution with LMAPS:

```bash
python main.py
```

A typical explicit Hydra command is:

```bash
HYDRA_FULL_ERROR=1 python main.py \
  problem=ffhq256_sr \
  algorithm=lmaps \
  pretrain=ffhq256 \
  problem.data.id_list=0-99 \
  exp_name=n_0.05
```

Command scripts are provided under `cmds/`:

```bash
CUDA_VISIBLE_DEVICES=0 bash cmds/sr.sh
CUDA_VISIBLE_DEVICES=0 bash cmds/inpaint-box.sh
CUDA_VISIBLE_DEVICES=0 bash cmds/deblur-gauss.sh
CUDA_VISIBLE_DEVICES=0 bash cmds/quant.sh
```

Scientific inverse-problem examples:

```bash
CUDA_VISIBLE_DEVICES=0 bash cmds/mri.sh
CUDA_VISIBLE_DEVICES=0 bash cmds/black-hole.sh
CUDA_VISIBLE_DEVICES=0 bash cmds/fwi.sh
CUDA_VISIBLE_DEVICES=0 bash cmds/inv-scatter.sh
```

For linear image operators with SVD support, use the SVD variant:

```bash
HYDRA_FULL_ERROR=1 python sample_batch.py \
  problem=ffhq256_sr_svd \
  algorithm=lmaps_svd \
  pretrain=ffhq256 \
  problem.data.id_list=0-99 \
  exp_name=n_0.05
```

## Configuration

The main Hydra entry point is `configs/config.yaml`.

Important LMAPS config fields:

- `algorithm.method.annealing_scheduler_config.num_steps`: number of outer annealing steps.
- `algorithm.method.diffusion_scheduler_config.num_steps`: denoising steps inside each annealing level.
- `algorithm.method.gd_config.num_steps`: inner local-MAP optimization steps.
- `algorithm.method.gd_config.lr`: optimizer learning rate.
- `algorithm.method.gd_config.thre`: transition threshold controlling the local-prior/data-consistency balance.
- `algorithm.method.gd_config.rho`: measurement-consistency weight.

The SVD variant uses `algorithm.method.lmaps_config.rho` and `algorithm.method.lmaps_config.thre` instead of `gd_config`.

## Outputs And Evaluation

Runs write outputs to:

```text
exps/inference/<problem>/<algorithm>/<exp_name>/
```

For image restoration tasks, reconstructions and observations are also saved under:

```text
exps/inference/<problem>/<algorithm>/<exp_name>/imgs/
```

Use the FID reporting helper for saved image reconstructions:

```bash
bash scripts/report_fid.sh exps/inference/ffhq256-sr/LMAPS/n_0.05 --device cuda
```

Per-problem evaluators compute task metrics such as PSNR, SSIM, LPIPS, relative error, data misfit, or black-hole imaging statistics, depending on the selected problem config.

## Data

See `Dataset_Card.md` for the scientific datasets inherited from InverseBench and used by LMAPS. Image restoration experiments use FFHQ256 and ImageNet256 problem configs under `configs/problem/`.

## Relation To InverseBench

InverseBench provides the underlying benchmark infrastructure, several scientific inverse-problem definitions, pretrained-prior conventions, and evaluator interfaces. This repository keeps that structure but is organized around the LMAPS method and its experiments. If you use the scientific tasks or inherited benchmark assets, please cite InverseBench in addition to LMAPS.

## Citation

If you use this repository, please cite the LMAPS paper:

```bibtex
@inproceedings{zhang2026localmaps,
  title={Local MAP Sampling for Diffusion Models},
  author={Shaorong Zhang and Rob Brekelmans and Greg Ver Steeg},
  booktitle={International Conference on Machine Learning},
  year={2026}
}
```

For the base benchmark infrastructure and scientific inverse-problem datasets, also cite InverseBench:

```bibtex
@inproceedings{zheng2025inversebench,
  title={InverseBench: Benchmarking Plug-and-Play Diffusion Priors for Inverse Problems in Physical Sciences},
  author={Hongkai Zheng and Wenda Chu and Bingliang Zhang and Zihui Wu and Austin Wang and Berthy Feng and Caifeng Zou and Yu Sun and Nikola Borislavov Kovachki and Zachary E. Ross and Katherine L. Bouman and Yisong Yue},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025},
  url={https://openreview.net/forum?id=U3PBITXNG6}
}
```

## License

This project is released under the MIT License. Portions of the framework are adapted from InverseBench; see `LICENSE` and upstream attribution for details.
