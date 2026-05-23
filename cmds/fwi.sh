# CUDA_VISIBLE_DEVICES=4 sh cmds/fwi.sh

HYDRA_FULL_ERROR=1 python main.py \
    problem=fwi \
    algorithm=lmaps \
    pretrain=fwi \
    algorithm.method.annealing_scheduler_config.num_steps=100 \
    algorithm.method.diffusion_scheduler_config.num_steps=5 \
    algorithm.method.gd_config.num_steps=20 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=0.1 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0.0 \
    algorithm.method.gd_config.rho=0.01 \
    exp_name=fwi