#!/usr/bin/env bash
set -e

conda create -y -n lmaps python=3.11
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lmaps && \
conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install omegaconf wandb accelerate piq hydra-core lmdb
pip install pydantic setuptools --upgrade
pip install devito==4.8.11 'dask[complete]'
pip install h5py sigpy
pip install numpy==1.26.4 ehtim pytest
conda install -c conda-forge pynfft
