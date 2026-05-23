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

Experiment scripts are under `cmds/`, for example:

```bash
CUDA_VISIBLE_DEVICES=0 bash cmds/sr.sh
CUDA_VISIBLE_DEVICES=0 bash cmds/inpaint-box.sh
CUDA_VISIBLE_DEVICES=0 bash cmds/deblur-gauss.sh
CUDA_VISIBLE_DEVICES=0 bash cmds/quant.sh
```

For the SVD version on supported linear image operators:

```bash
HYDRA_FULL_ERROR=1 python sample_batch.py \
  problem=ffhq256_sr_svd \
  algorithm=lmaps_svd \
  pretrain=ffhq256 \
  problem.data.id_list=0-99 \
  exp_name=n_0.05
```

## Main Files

- `algo/lmaps.py`: gradient-based LMAPS.
- `algo/lmaps_svd.py`: SVD-based LMAPS update.
- `configs/algorithm/lmaps.yaml`: default LMAPS config.
- `configs/algorithm/lmaps_svd.yaml`: default SVD-LMAPS config.
- `configs/problem/`: inverse-problem configs.
- `configs/pretrain/`: pretrained prior configs.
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
