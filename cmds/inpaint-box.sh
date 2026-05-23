# CUDA_VISIBLE_DEVICES=5 sh cmds/inpaint-box.sh

HYDRA_FULL_ERROR=1 python main.py \
    problem=imagenet256_inpaint_box \
    algorithm=lmaps \
    pretrain=imagenet256 \
    problem.data.id_list=0-99 \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.diffusion_scheduler_config.num_steps=5 \
    algorithm.method.gd_config.num_steps=100 \
    algorithm.method.gd_config.lr=0.02 \
    algorithm.method.gd_config.thre=0.5 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=50 \
    exp_name=n_0.05
    
HYDRA_FULL_ERROR=1 python main.py \
    problem=ffhq256_inpaint_box \
    algorithm=lmaps \
    pretrain=ffhq256 \
    problem.data.id_list=0-99 \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.diffusion_scheduler_config.num_steps=5 \
    algorithm.method.gd_config.num_steps=100 \
    algorithm.method.gd_config.lr=0.02 \
    algorithm.method.gd_config.thre=0.5 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=50 \
    exp_name=n_0.05

