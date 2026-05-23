# CUDA_VISIBLE_DEVICES=6 sh cmds/inpaint-random.sh


HYDRA_FULL_ERROR=1 python main.py \
    problem=imagenet256_inpaint_random \
    algorithm=lmaps \
    pretrain=imagenet256 \
    num_samples=1 \
    problem.data.id_list=0-99 \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.gd_config.num_steps=100 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=0.22 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=100 \
    exp_name=n_0.05
    
HYDRA_FULL_ERROR=1 python main.py \
    problem=ffhq256_inpaint_random \
    algorithm=lmaps \
    pretrain=ffhq256 \
    num_samples=1 \
    problem.data.id_list=0-99 \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.gd_config.num_steps=100 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=0.22 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=100 \
    exp_name=n_0.05
