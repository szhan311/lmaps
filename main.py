'''
This file runs algorithms to solve inverse problems and evaluate the results.

Inference steps:
1. instantiate the forward model
2. instantiate the dataloder for test data
3. load the pretrained diffusion model
4. run the inference algorithm

Evaluation steps:
1. instantiate the evaluation metric(s)
2. evaluate the results
'''
import os
from omegaconf import OmegaConf
import pickle
import hydra
from hydra.utils import instantiate
import torchvision.utils as tu


import torch
from torch.utils.data import DataLoader

from utils.helper import open_url, create_logger


def require_wandb():
    try:
        import wandb
    except Exception as exc:
        raise RuntimeError("wandb logging was requested, but wandb could not be imported.") from exc
    return wandb

def postprocess(x):
    if isinstance(x, list):
        return [torch.clamp((v + 1) / 2, 0.0, 1.0) for v in x]
    else:
        return torch.clamp((x + 1) / 2, 0.0, 1.0)


def preprocess(x):
    return torch.clamp(x * 2 - 1, -1.0, 1.0)


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if config.tf32:
        torch.set_float32_matmul_precision("high")
    # set random seed
    torch.manual_seed(config.seed)

    wandb = None
    if config.wandb:
        wandb = require_wandb()
        problem_name = config.get('problem')['name']
        wandb.init(project=problem_name, group=config.algorithm.name, 
                   config=OmegaConf.to_container(config), 
                   reinit=True, settings=wandb.Settings(start_method="fork"))
        config = OmegaConf.create(dict(wandb.config)) # necessary for wandb sweep because wandb.config will be overwritten by sweep agent right after wandb.init
    # set up directory for logging and saving data
    exp_dir = os.path.join(config.problem.exp_dir, config.algorithm.name, config.exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    logger = create_logger(exp_dir)
    # save config
    OmegaConf.save(config, os.path.join(exp_dir, 'config.yaml'))

    # print(OmegaConf.to_yaml(config.algorithm))
    logger.info(f"Algorithm config:\n{OmegaConf.to_yaml(config.algorithm)}")

    forward_op = instantiate(config.problem.model, device=device)
    testset = instantiate(config.problem.data)
    testloader = DataLoader(testset, batch_size=1, shuffle=False)

    logger.info(f"Loaded {len(testset)} test samples...")
    # load pre-trained model
    ckpt_path = config.problem.prior

    try:
        with open_url(ckpt_path, 'rb') as f:
            ckpt = pickle.load(f)
            net = ckpt['ema'].to(device)
    except:
        net = instantiate(config.pretrain.model)
        ckpt = torch.load(config.problem.prior, map_location=device)
        # net.model.load_state_dict(ckpt)
        if 'ema' in ckpt.keys():
            net.load_state_dict(ckpt['ema'])
        else:
            net.load_state_dict(ckpt['net'])
        net = net.to(device)

    del ckpt
    net.eval()
    if config.compile:
        net = torch.compile(net)
    logger.info(f"Loaded pre-trained model from {config.problem.prior}...")
    # set up algorithm
    algo = instantiate(config.algorithm.method, forward_op=forward_op, net=net)
    # set up evaluator

    evaluator = instantiate(config.problem.evaluator, forward_op=forward_op)

    for i, data in enumerate(testloader):
        if isinstance(data, torch.Tensor):
            data = data.to(device)
        elif isinstance(data, dict):
            assert 'target' in data.keys(), "'target' must be in the data dict"
            for key, val in data.items():
                if isinstance(val, torch.Tensor):
                    data[key] = val.to(device)
        data_id = testset.id_list[i]
        save_path = os.path.join(exp_dir, f'result_{data_id}.pt')
        
        
        if config.inference:
            # get the observation
            
            observation = forward_op(data)
            target = data['target']
            
            # run the algorithm
            logger.info(f'Running inference on test sample {data_id}...')
            
            # used = torch.cuda.memory_allocated() / 1024**3
            # logger.info(f"[{i}] Used GPU memory (before sampling): {used:.2f} GB")
            
            recon = algo.inference(observation, num_samples=config.num_samples)
            logger.info(f'Peak GPU memory usage: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB')
            
            # used = torch.cuda.memory_allocated() / 1024**3
            # logger.info(f"[{i}] Used GPU memory (after sampling): {used:.2f} GB")
            
            result_dict = {
                'observation': forward_op.unnormalize(forward_op.hpy(observation)).cpu(),
                'recon': forward_op.unnormalize(recon).cpu(),
                'target': forward_op.unnormalize(target).cpu(),
            }
            # print(forward_op.unnormalize(recon).min(), forward_op.unnormalize(recon).max())
            torch.save(result_dict, save_path)
            logger.info(f"Saved results to {save_path}.")
            print(config.problem.name)
            if 'ffhq' in config.problem.name or 'imagenet' in config.problem.name:
                save_path_img = os.path.join(exp_dir,'imgs')
                os.makedirs(save_path_img, exist_ok=True)
                print(f"Saved recon images to {save_path_img}/recon_{data_id}.png.")
                tu.save_image((result_dict['recon']), f'{save_path_img}/recon_{data_id}.png')
                tu.save_image((result_dict['observation']), f'{save_path_img}/obs_{data_id}.png')
        else:
            # load the results
            observation = forward_op(data)
            result_dict = torch.load(save_path)
            logger.info(f"Loaded results from {save_path}.")
        # evaluate the results
        metric_dict = evaluator(pred=result_dict['recon'], target=result_dict['target'], observation=result_dict['observation'])
        logger.info(f"Metric results: {metric_dict}...")
        
        # used = torch.cuda.memory_allocated() / 1024**3
        # logger.info(f"[{i}] Used GPU memory: {used:.2f} GB")
        

    logger.info("Evaluation completed...")
    
    
    # aggregate the results
    metric_state = evaluator.compute()
    logger.info(f"Final metric results: {metric_state}...")
    if config.wandb:
        wandb.log(metric_state)
        wandb.finish()


if __name__ == "__main__":
    main()
