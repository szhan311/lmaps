# CUDA_VISIBLE_DEVICES=4 sh cmds/mri.sh


# HYDRA_FULL_ERROR=1 python main.py \
#     problem=multi-coil-mri-knee-lmdb \
#     algorithm=lmaps \
#     pretrain=mri-knee-mvue \
#     problem.model.acceleration_ratio=4 \
#     problem.data.simulated_kspace=true \
#     algorithm.method.annealing_scheduler_config.num_steps=200 \
#     algorithm.method.diffusion_scheduler_config.num_steps=1 \
#     algorithm.method.gd_config.num_steps=100 \
#     algorithm.method.gd_config.lr=0.01 \
#     algorithm.method.gd_config.thre=0.0 \
#     algorithm.method.gd_config.lr_decay_rate=1 \
#     algorithm.method.gd_config.boot=0 \
#     algorithm.method.gd_config.rho=100 \
#     exp_name=acc_4_sim


# HYDRA_FULL_ERROR=1 python main.py \
#     problem=multi-coil-mri-knee-lmdb \
#     algorithm=lmaps \
#     pretrain=mri-knee-mvue \
#     problem.model.acceleration_ratio=8 \
#     problem.data.simulated_kspace=true \
#     algorithm.method.annealing_scheduler_config.num_steps=200 \
#     algorithm.method.diffusion_scheduler_config.num_steps=1 \
#     algorithm.method.gd_config.num_steps=100 \
#     algorithm.method.gd_config.lr=0.01 \
#     algorithm.method.gd_config.thre=0.0 \
#     algorithm.method.gd_config.lr_decay_rate=1 \
#     algorithm.method.gd_config.boot=0 \
#     algorithm.method.gd_config.rho=100 \
#     exp_name=acc_8_sim

HYDRA_FULL_ERROR=1 python main.py \
    problem=multi-coil-mri-knee-lmdb \
    algorithm=lmaps \
    pretrain=mri-knee-mvue \
    problem.model.acceleration_ratio=4 \
    problem.data.simulated_kspace=false \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.diffusion_scheduler_config.num_steps=5 \
    algorithm.method.gd_config.num_steps=100 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=0.4 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0.0 \
    algorithm.method.gd_config.rho=150 \
    exp_name=acc_4_raw

HYDRA_FULL_ERROR=1 python main.py \
    problem=multi-coil-mri-knee-lmdb \
    algorithm=lmaps \
    pretrain=mri-knee-mvue \
    problem.model.acceleration_ratio=8 \
    problem.data.simulated_kspace=false \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.diffusion_scheduler_config.num_steps=5 \
    algorithm.method.gd_config.num_steps=100 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=0.4 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0.0 \
    algorithm.method.gd_config.rho=150 \
    exp_name=acc_8_raw