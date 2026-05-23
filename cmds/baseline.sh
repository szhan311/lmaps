# CUDA_VISIBLE_DEVICES=4 sh cmds/baseline.sh

# # PnP-DM
# HYDRA_FULL_ERROR=1 python main.py \
#     problem=multi-coil-mri-knee-lmdb \
#     algorithm=pnpdm \
#     pretrain=mri-knee-mvue \
#     problem.model.acceleration_ratio=4 \
#     problem.data.simulated_kspace=true \
#     algorithm.method.lgvd_config.tau=1.02e-3 \
#     exp_name=acc_4_sim


# HYDRA_FULL_ERROR=1 python main.py \
#     problem=multi-coil-mri-knee-lmdb \
#     algorithm=pnpdm \
#     pretrain=mri-knee-mvue \
#     problem.model.acceleration_ratio=4 \
#     problem.data.simulated_kspace=false \
#     algorithm.method.lgvd_config.tau=1.15e-2 \
#     exp_name=acc_4_raw

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_deblur_gauss \
#     algorithm=daps \
#     pretrain=ffhq256 \
#     problem.model.sigma_noise=0.05 \
#     algorithm.method.annealing_scheduler_config.num_steps=200 \
#     algorithm.method.diffusion_scheduler_config.num_steps=5 \
#     algorithm.method.lgvd_config.num_steps=100 \
#     algorithm.method.lgvd_config.lr=1e-4 \
#     algorithm.method.lgvd_config.tau=0.01 \
#     algorithm.method.lgvd_config.lr_min_ratio=0.01 \
#     problem.data.id_list=0-9 \
#     exp_name=n_0.05

sigma_y=0.05
dataset=ffhq
for dataset in ffhq imagenet; do
# HYDRA_FULL_ERROR=1 python main.py \
#     problem=${dataset}256_sr_svd \
#     problem.model.sigma_noise=${sigma_y} \
#     algorithm=mapga \
#     batch_size=1 \
#     algorithm.method.annealing_scheduler_config.num_steps=20 \
#     pretrain=${dataset}256 \
#     problem.data.id_list=0-99 \
#     exp_name=n_${sigma_y}

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=${dataset}256_inpaint_box_svd \
#     problem.model.sigma_noise=${sigma_y} \
#     algorithm=mapga \
#     batch_size=1 \
#     algorithm.method.annealing_scheduler_config.num_steps=20 \
#     pretrain=${dataset}256 \
#     problem.data.id_list=0-99 \
#     exp_name=n_${sigma_y}

HYDRA_FULL_ERROR=1 python main.py \
    problem=${dataset}256_inpaint_random_svd \
    problem.model.sigma_noise=${sigma_y} \
    algorithm=mapga \
    batch_size=1 \
    algorithm.method.annealing_scheduler_config.num_steps=20 \
    pretrain=${dataset}256 \
    problem.data.id_list=0-99 \
    exp_name=n_${sigma_y}
done