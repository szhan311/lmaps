# Command Presets

The old per-task shell scripts have been consolidated into:

```bash
python scripts/run_lmaps.py --list
```

Examples:

```bash
python scripts/run_lmaps.py sr --dataset ffhq --gpu 0
python scripts/run_lmaps.py inpaint-box --dataset all --gpu 0
python scripts/run_lmaps.py sr-svd --dataset ffhq --rho sweep --gpu 0
python scripts/run_lmaps.py mri --acceleration 4 --measurement raw --gpu 0
python scripts/run_lmaps.py black-hole --obs-ratio 0.03 --gpu 0
```

Extra Hydra overrides can be appended after `--`:

```bash
python scripts/run_lmaps.py sr --dataset ffhq -- problem.data.id_list=0-9 exp_name=debug
```
