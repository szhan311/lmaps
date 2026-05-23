# conda activate ibench2
# CUDA_VISIBLE_DEVICES=1 sh cmds/black-hole.sh

for thre in 0.1; do
HYDRA_FULL_ERROR=1 python main.py \
    problem=blackhole \
    algorithm=lmaps \
    pretrain=blackhole \
    problem.data.id_list=0-99 \
    problem.model.observation_time_ratio=1 \
    algorithm.method.annealing_scheduler_config.num_steps=100 \
    algorithm.method.diffusion_scheduler_config.num_steps=1 \
    algorithm.method.gd_config.num_steps=200 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=$thre \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=0.01 \
    exp_name=obs_time_ratio_1
done

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=blackhole \
#     algorithm=lmaps \
#     pretrain=blackhole \
#     problem.data.id_list=0-99 \
#     problem.model.observation_time_ratio=0.1 \
#     algorithm.method.annealing_scheduler_config.num_steps=100 \
#     algorithm.method.diffusion_scheduler_config.num_steps=1 \
#     algorithm.method.gd_config.num_steps=200 \
#     algorithm.method.gd_config.lr=0.005 \
#     algorithm.method.gd_config.thre=0.1 \
#     algorithm.method.gd_config.lr_decay_rate=1 \
#     algorithm.method.gd_config.boot=0.0 \
#     algorithm.method.gd_config.rho=0.03 \
#     exp_name=obs_time_ratio_0.1


HYDRA_FULL_ERROR=1 python main.py \
    problem=blackhole \
    algorithm=lmaps \
    pretrain=blackhole \
    problem.data.id_list=0-99 \
    problem.model.observation_time_ratio=0.03 \
    algorithm.method.annealing_scheduler_config.num_steps=100 \
    algorithm.method.diffusion_scheduler_config.num_steps=1 \
    algorithm.method.gd_config.num_steps=200 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=0.05 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=0.05 \
    exp_name=obs_time_ratio_0.03
