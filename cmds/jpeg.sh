# CUDA_VISIBLE_DEVICES=7 sh cmds/jpeg.sh

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=imagenet256_jpeg \
#     algorithm=lmaps \
#     pretrain=imagenet256 \
#     problem.data.id_list=0-99 \
#     algorithm.method.annealing_scheduler_config.num_steps=200 \
#     algorithm.method.gd_config.num_steps=20 \
#     algorithm.method.gd_config.lr=0.2 \
#     algorithm.method.gd_config.thre=0.5 \
#     algorithm.method.gd_config.lr_decay_rate=1 \
#     algorithm.method.gd_config.boot=0 \
#     algorithm.method.gd_config.rho=5 \
#     exp_name=n_0.05

HYDRA_FULL_ERROR=1 python main.py \
    problem=ffhq256_jpeg \
    algorithm=lmaps \
    pretrain=ffhq256 \
    problem.data.id_list=0-99 \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.gd_config.num_steps=20 \
    algorithm.method.gd_config.lr=0.2 \
    algorithm.method.gd_config.thre=0.4 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=5 \
    exp_name=n_0.05



# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_jpeg \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     problem.data.id_list=0-99 \
#     problem.model.sigma_noise=0.01 \
#     algorithm.method.eta=1 \
#     algorithm.method.annealing_scheduler_config.num_steps=200 \
#     algorithm.method.gd_config.num_steps=20 \
#     algorithm.method.gd_config.lr=1 \
#     algorithm.method.gd_config.thre=0.4 \
#     algorithm.method.gd_config.lr_decay_rate=1 \
#     algorithm.method.gd_config.boot=0 \
#     algorithm.method.gd_config.rho=1 \
#     exp_name=n_0.01

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_jpeg \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     problem.data.id_list=0-99 \
#     problem.model.sigma_noise=0.01 \
#     algorithm.method.eta=1 \
#     algorithm.method.annealing_scheduler_config.num_steps=200 \
#     algorithm.method.gd_config.num_steps=20 \
#     algorithm.method.gd_config.lr=1 \
#     algorithm.method.gd_config.thre=0.4 \
#     algorithm.method.gd_config.lr_decay_rate=1 \
#     algorithm.method.gd_config.boot=0 \
#     algorithm.method.gd_config.rho=1 \
#     exp_name=n_0.01