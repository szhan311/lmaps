# CUDA_VISIBLE_DEVICES=4 sh cmds/hdr.sh

HYDRA_FULL_ERROR=1 python main.py \
    problem=imagenet256_hdr \
    algorithm=lmaps \
    pretrain=imagenet256 \
    problem.data.id_list=0-99 \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.diffusion_scheduler_config.num_steps=1 \
    algorithm.method.gd_config.num_steps=100 \
    algorithm.method.gd_config.lr=0.04 \
    algorithm.method.gd_config.thre=0.2 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=10 \
    exp_name=n_0.05

HYDRA_FULL_ERROR=1 python main.py \
    problem=ffhq256_hdr \
    algorithm=lmaps \
    pretrain=ffhq256 \
    problem.data.id_list=0-99 \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.diffusion_scheduler_config.num_steps=1 \
    algorithm.method.gd_config.num_steps=100 \
    algorithm.method.gd_config.lr=0.04 \
    algorithm.method.gd_config.thre=0.2 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=10 \
    exp_name=n_0.05

