export CUDA_VISIBLE_DEVICES=2
source ~/anaconda3/bin/activate
conda activate ibench

# #!/usr/bin/env bash
# set -euo pipefail
# export CUDA_DEVICE_ORDER=PCI_BUS_ID

# # 依次分配 GPU ID
# scripts=("sr.sh" "pr.sh" "jpeg.sh" "inpaint-box.sh" "deblur-gauss.sh" "deblur-motion.sh" "deblur-nonlinear.sh" "hdr.sh")

# mkdir -p logs

# for i in "${!scripts[@]}"; do
#     CUDA_VISIBLE_DEVICES=$i \
#     HYDRA_FULL_ERROR=1 \
#     nohup bash "${scripts[$i]}" > "logs/${scripts[$i]%.sh}_g${i}.out" 2>&1 &
# done

# wait


# CUDA_VISIBLE_DEVICES=1 sh cmds/deblur-gauss.sh
# sh cmds/deblur-motion.sh
# sh cmds/deblur-nonlinear.sh
# sh cmds/sr.sh
# sh cmds/inpaint-box.sh
# sh cmds/inpaint-random.sh
# sh cmds/hdr.sh
# sh cmds/pr.sh
# sh cmds/jpeg.sh


# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_sr_svd \
#     algorithm=mas \
#     pretrain=ffhq256 \
#     exp_name=n_0.05  \

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_sr_svd \
#     algorithm=mas \
#     pretrain=ffhq256 \
#     problem.data.id_list=0-9 \
#     exp_name=n_0.05
    

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_inpaint_box_svd \
#     algorithm=mas \
#     pretrain=ffhq256 \
#     problem.data.id_list=0-9 \
#     exp_name=n_0.05  \

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_deblur_svd \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     problem.data.id_list=0-9 \
#     exp_name=n_0.05  \

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_pr \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     exp_name=n_0.05  \

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_inpaint \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     exp_name=ffhq256_inpaint

HYDRA_FULL_ERROR=1 python main.py \
    problem=ffhq256_deblur_nonlinear \
    algorithm=daps \
    pretrain=ffhq256 \
    exp_name=n_0.05

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_deblur_motion \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     exp_name=n_0.05

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_jpeg \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     exp_name=n_0.05

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_hdr \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     exp_name=n_0.05  \

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_deblur \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     exp_name=n_0.05

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_sr \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     problem.data.id_list=0-9 \
#     exp_name=n_0.05

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_inpaint_random \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     problem.data.id_list=0-9 \
#     exp_name=n_0.05

# HYDRA_FULL_ERROR=1 python main.py \
#     problem=ffhq256_inpaint_box \
#     algorithm=lmaps \
#     pretrain=ffhq256 \
#     problem.data.id_list=0-9 \
#     exp_name=n_0.05