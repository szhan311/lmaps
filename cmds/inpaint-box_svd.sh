# CUDA_VISIBLE_DEVICES=1 sh cmds/inpaint-box_svd.sh
sigma_y=0.05
dataset=imagenet
for dataset in imagenet; do
HYDRA_FULL_ERROR=1 python sample_batch.py \
    problem=${dataset}256_inpaint_box_svd \
    problem.model.sigma_noise=${sigma_y} \
    algorithm=lmaps_svd \
    batch_size=1 \
    algorithm.method.lmaps_config.rho=50 \
    algorithm.method.lmaps_config.thre=0.5 \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.diffusion_scheduler_config.num_steps=5 \
    pretrain=${dataset}256 \
    problem.data.id_list=0-99 \
    exp_name=n_${sigma_y}
done

# sigma_y=0.05
# dataset=ffhq
# HYDRA_FULL_ERROR=1 python main.py \
#     problem=${dataset}256_inpaint_box_svd \
#     problem.model.sigma_noise=${sigma_y} \
#     algorithm=mapga \
#     batch_size=1 \
#     algorithm.method.annealing_scheduler_config.num_steps=20 \
#     pretrain=${dataset}256 \
#     problem.data.id_list=0-99 \
#     exp_name=n_${sigma_y}