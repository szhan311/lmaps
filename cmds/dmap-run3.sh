
# CUDA_VISIBLE_DEVICES=6 sh cmds/dmap-run3.sh

for problem in ffhq256_deblur_nonlinear; do
HYDRA_FULL_ERROR=1 python main.py \
    problem=$problem \
    algorithm=dmap \
    pretrain=ffhq256 \
    problem.data.id_list=0-99 \
    algorithm.method.diffusion_scheduler_config.num_steps=200 \
    algorithm.method.inner_steps=20 \
    algorithm.method.guidance_scale=0.1 \
    exp_name=n_0.05
done
