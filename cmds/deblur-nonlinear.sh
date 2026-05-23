# CUDA_VISIBLE_DEVICES=3 sh cmds/deblur-nonlinear.sh

for thre in 0.05; do
for dataset in ffhq imagenet; do
HYDRA_FULL_ERROR=1 python main.py \
    problem=${dataset}256_deblur_nonlinear \
    algorithm=lmaps \
    pretrain=${dataset}256 \
    problem.data.id_list=0-99 \
    algorithm.method.annealing_scheduler_config.num_steps=100 \
    algorithm.method.diffusion_scheduler_config.num_steps=1 \
    algorithm.method.gd_config.num_steps=20 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=$thre \
    algorithm.method.gd_config.lr_decay_rate=0.98 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=10 \
    exp_name=n_0.05_fast
done
done

# for thre in 0.08; do
# HYDRA_FULL_ERROR=1 python main.py \
#     problem=imagenet256_deblur_nonlinear \
#     algorithm=lmaps \
#     pretrain=imagenet256 \
#     problem.data.id_list=0-99 \
#     algorithm.method.annealing_scheduler_config.num_steps=200 \
#     algorithm.method.diffusion_scheduler_config.num_steps=5 \
#     algorithm.method.gd_config.num_steps=200 \
#     algorithm.method.gd_config.lr=0.005 \
#     algorithm.method.gd_config.thre=$thre \
#     algorithm.method.gd_config.lr_decay_rate=0.98 \
#     algorithm.method.gd_config.boot=0 \
#     algorithm.method.gd_config.rho=4 \
#     exp_name=n_0.05
# done

