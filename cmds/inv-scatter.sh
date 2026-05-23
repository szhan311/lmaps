# CUDA_VISIBLE_DEVICES=2 sh cmds/inv-scatter.sh
# HYDRA_FULL_ERROR=1 python main.py \
#     problem=inv-scatter \
#     algorithm=lmaps \
#     pretrain=inv-scatter \
#     problem.model.numRec=360 \
#     algorithm.method.annealing_scheduler_config.num_steps=200 \
#     algorithm.method.diffusion_scheduler_config.num_steps=1 \
#     algorithm.method.gd_config.num_steps=50 \
#     algorithm.method.gd_config.lr=1 \
#     algorithm.method.gd_config.thre=0 \
#     algorithm.method.gd_config.lr_decay_rate=1 \
#     algorithm.method.gd_config.boot=0 \
#     algorithm.method.gd_config.rho=5000 \
#     exp_name=numRec_360


# HYDRA_FULL_ERROR=1 python main.py \
#     problem=inv-scatter \
#     algorithm=lmaps \
#     pretrain=inv-scatter \
#     problem.model.numRec=180 \
#     algorithm.method.annealing_scheduler_config.num_steps=200 \
#     algorithm.method.diffusion_scheduler_config.num_steps=1 \
#     algorithm.method.gd_config.num_steps=50 \
#     algorithm.method.gd_config.lr=1 \
#     algorithm.method.gd_config.thre=0 \
#     algorithm.method.gd_config.lr_decay_rate=1 \
#     algorithm.method.gd_config.boot=0 \
#     algorithm.method.gd_config.rho=10000 \
#     exp_name=numRec_180

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=inv-scatter \
#     algorithm=lmaps \
#     pretrain=inv-scatter \
#     problem.model.numRec=60 \
#     algorithm.method.annealing_scheduler_config.num_steps=400 \
#     algorithm.method.diffusion_scheduler_config.num_steps=1 \
#     algorithm.method.gd_config.num_steps=50 \
#     algorithm.method.gd_config.lr=1 \
#     algorithm.method.gd_config.thre=0.0 \
#     algorithm.method.gd_config.lr_decay_rate=1 \
#     algorithm.method.gd_config.boot=0 \
#     algorithm.method.gd_config.rho=30000 \
#     exp_name=numRec_60

# DDNM

HYDRA_FULL_ERROR=1 python main.py \
    problem=inv-scatter \
    algorithm=ddnm \
    pretrain=inv-scatter \
    problem.model.numRec=60 \
    exp_name=numRec_60