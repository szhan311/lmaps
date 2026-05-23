# CUDA_VISIBLE_DEVICES=2 sh cmds/deblur-motion.sh

HYDRA_FULL_ERROR=1 python main.py \
    problem=imagenet256_deblur_motion \
    algorithm=lmaps \
    pretrain=imagenet256 \
    problem.data.id_list=0-99 \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.gd_config.num_steps=100 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=0.25 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=100 \

    
HYDRA_FULL_ERROR=1 python main.py \
    problem=ffhq256_deblur_motion \
    algorithm=lmaps \
    pretrain=ffhq256 \
    problem.data.id_list=0-99 \
    algorithm.method.annealing_scheduler_config.num_steps=200 \
    algorithm.method.gd_config.num_steps=100 \
    algorithm.method.gd_config.lr=0.01 \
    algorithm.method.gd_config.thre=0.25 \
    algorithm.method.gd_config.lr_decay_rate=1 \
    algorithm.method.gd_config.boot=0 \
    algorithm.method.gd_config.rho=100 \


