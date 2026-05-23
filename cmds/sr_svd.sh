# CUDA_VISIBLE_DEVICES=2 sh cmds/sr_svd.sh
sigma_y=0.05
dataset=ffhq
for rho in 0 0.001 0.005 0.01 0.05 0.1  0.5 1; do
HYDRA_FULL_ERROR=1 python sample_batch.py \
    problem=${dataset}256_sr_svd \
    problem.model.sigma_noise=${sigma_y} \
    algorithm=lmaps_svd \
    batch_size=1 \
    algorithm.method.lmaps_config.rho=$rho \
    algorithm.method.lmaps_config.thre=0.15 \
    algorithm.method.annealing_scheduler_config.num_steps=20 \
    pretrain=${dataset}256 \
    problem.data.id_list=0-99 \
    exp_name=n_${sigma_y}_$rho
done
# sigma_y=0.05
# dataset=ffhq
# HYDRA_FULL_ERROR=1 python main.py \
#     problem=${dataset}256_sr_svd \
#     problem.model.sigma_noise=${sigma_y} \
#     algorithm=mapga \
#     batch_size=1 \
#     algorithm.method.annealing_scheduler_config.num_steps=20 \
#     pretrain=${dataset}256 \
#     problem.data.id_list=0-10 \
#     exp_name=n_${sigma_y}_$rho

