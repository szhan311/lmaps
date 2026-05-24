# LMAPS: Local MAP Sampling

This repository contains the implementation of **Local MAP Sampling (LMAPS)** for diffusion-model-based inverse problems.

LMAPS solves a local maximum-a-posteriori subproblem along the reverse diffusion trajectory. The code is adapted from the [InverseBench](https://github.com/devzhk/InverseBench) framework, but this repository is organized around the LMAPS method and experiments.

## Setup

Create the environment:

```bash
bash env.sh
conda activate lmaps
```

Large files are not included in this repository. Put local assets in the expected paths:

```text
checkpoints/
data/
exps/
cache/
```

If data is stored outside the repository, keep `data/` as a relative symlink instead of committing machine-specific absolute paths.

## Run

The default config is FFHQ256 super-resolution with LMAPS:

```bash
python main.py
```

Example explicit command:

```bash
HYDRA_FULL_ERROR=1 python main.py \
  problem=ffhq256_sr \
  algorithm=lmaps \
  pretrain=ffhq256 \
  problem.data.id_list=0-99 \
  exp_name=n_0.05
```

LMAPS experiment presets are consolidated in `scripts/run_lmaps.py`:

```bash
python scripts/run_lmaps.py --list
python scripts/run_lmaps.py sr --dataset ffhq --gpu 0
python scripts/run_lmaps.py inpaint-box --dataset all --gpu 0
python scripts/run_lmaps.py quant --dataset all --gpu 0
```

For the SVD version on supported linear image operators:

```bash
python scripts/run_lmaps.py sr-svd --dataset ffhq --rho 0.05 --gpu 0
python scripts/run_lmaps.py sr-svd --dataset ffhq --rho sweep --gpu 0
```

Scientific inverse-problem presets are also available:

```bash
python scripts/run_lmaps.py mri --acceleration 4 --measurement raw --gpu 0
python scripts/run_lmaps.py black-hole --obs-ratio 0.03 --gpu 0
python scripts/run_lmaps.py lis --num-rec 360 --gpu 0
python scripts/run_lmaps.py fwi --gpu 0
```

## Main Files

- `algo/lmaps.py`: gradient-based LMAPS.
- `algo/lmaps_svd.py`: SVD-based LMAPS update.
- `configs/algorithm/lmaps.yaml`: default LMAPS config.
- `configs/algorithm/lmaps_svd.yaml`: default SVD-LMAPS config.
- `configs/problem/`: inverse-problem configs.
- `configs/pretrain/`: pretrained prior configs.
- `scripts/run_lmaps.py`: consolidated experiment preset runner.
- `scripts/report_fid.py`: FID reporting for saved image reconstructions.

## Outputs

Runs save results under:

```text
exps/inference/<problem>/<algorithm>/<exp_name>/
```

For image restoration tasks, reconstructions are saved under:

```text
exps/inference/<problem>/<algorithm>/<exp_name>/imgs/
```

Compute FID for saved reconstructions:

```bash
bash scripts/report_fid.sh exps/inference/ffhq256-sr/LMAPS/n_0.05 --device cuda
```

## Citation

```bibtex
@inproceedings{zhang2026localmaps,
  title={Local MAP Sampling for Diffusion Models},
  author={Shaorong Zhang and Rob Brekelmans and Greg Ver Steeg},
  booktitle={International Conference on Machine Learning},
  year={2026}
}
```

This repository builds on InverseBench. If you use inherited benchmark components or scientific inverse-problem data, please also cite:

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

MIT License. Portions of the code are adapted from InverseBench.
