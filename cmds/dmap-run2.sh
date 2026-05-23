# CUDA_VISIBLE_DEVICES=5 sh cmds/dmap-run2.sh
for problem in imagenet256_deblur_gauss imagenet256_deblur_motion; do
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