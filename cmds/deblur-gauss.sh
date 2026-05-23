# CUDA_VISIBLE_DEVICES=1 sh cmds/deblur-gauss.sh

# for dataset in ffhq; do
# for diff_steps in 20 50 100 200 500; do
# for opt_steps in 10 20 40 60 80 100 200; do
# HYDRA_FULL_ERROR=1 python sample_batch.py \
#     problem=${dataset}256_deblur_gauss \
#     algorithm=lmaps \
#     pretrain=${dataset}256 \
#     problem.data.id_list=0-99 \
#     batch_size=20 \
#     algorithm.method.annealing_scheduler_config.num_steps=${diff_steps} \
#     algorithm.method.gd_config.num_steps=${opt_steps} \
#     algorithm.method.gd_config.lr=0.01 \
#     algorithm.method.gd_config.thre=0.22 \
#     algorithm.method.gd_config.lr_decay_rate=1 \
#     algorithm.method.gd_config.boot=0 \
#     algorithm.method.gd_config.rho=100 \
#     exp_name=n_0.05_opt_${opt_steps}_diff_${diff_steps}
# done
# done
# done

HYDRA_FULL_ERROR=1 python main.py \
    problem=ffhq256_deblur_gauss \
    algorithm=lmaps \
    pretrain=ffhq256 \
    problem.data.id_list=0-9 \
    algorithm.method.annealing_scheduler_config.num_steps=20 \
    algorithm.method.gd_config.num_steps=20 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=0.22 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=100 \
    exp_name=n_0.05