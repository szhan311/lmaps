
# CUDA_VISIBLE_DEVICES=4 sh cmds/dmap-run1.sh

# for problem in ffhq256_sr ffhq256_inpaint_box ffhq256_inpaint_random ffhq256_deblur_gauss ffhq256_deblur_motion; do
# HYDRA_FULL_ERROR=1 python main.py \
#     problem=$problem \
#     algorithm=dmap \
#     pretrain=ffhq256 \
#     problem.data.id_list=0-99 \
#     algorithm.method.diffusion_scheduler_config.num_steps=1000 \
#     algorithm.method.inner_steps=2 \
#     algorithm.method.guidance_scale=1 \
#     exp_name=n_0.05
# done

for problem in imagenet256_sr imagenet256_inpaint_box imagenet256_inpaint_random; do
HYDRA_FULL_ERROR=1 python main.py \
    problem=$problem \
    algorithm=dmap \
    pretrain=imagenet256 \
    problem.data.id_list=0-99 \
    algorithm.method.diffusion_scheduler_config.num_steps=1000 \
    algorithm.method.inner_steps=2 \
    algorithm.method.guidance_scale=1 \
    exp_name=n_0.05
done