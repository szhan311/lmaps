import torch
import tqdm
from .base import Algo
import numpy as np
import wandb
from utils.scheduler import Scheduler
from utils.diffusion import DiffusionSampler
import torch.nn.functional as F
from utils.helper import has_svd
import torchvision.utils as tu

import os


@torch.no_grad()
def mapga(operator, x0_pred, y, sigma_eps=0.05, sigma_y=0.05):
    
    eta = sigma_eps ** 2 / (sigma_y ** 2+1e-6)
    # eta = 0.1
    # print(eta)
    img_shape = x0_pred.shape
    y = y.reshape(y.shape[0], -1) # shape (bs, m)
    
    x0 = x0_pred.reshape(x0_pred.shape[0], -1) # shape (bs, d)        
    residual = y - operator.A(x0)
    grad_likelihood = operator.A_pinv_plus(residual, eta=eta)
    
    return grad_likelihood.reshape(img_shape)



class MAPGA(Algo):
    """
        Implementation of decoupled annealing posterior sampling.
    """
    def __init__(self, net, forward_op, annealing_scheduler_config={}, diffusion_scheduler_config={}, mapga_config={}):
        """
            Initializes the MAP-GA sampler with the given configurations.

            Parameters:
            
        """
        super(MAPGA, self).__init__(net, forward_op)
        # assert has_svd(forward_op), "MAS only works with linear forward operators, which can be decomposed via SVD"
        self.net = net
        # self.net.eval().requires_grad_(False)
        self.forward_op = forward_op
        # annealing_scheduler_config, diffusion_scheduler_config = self._check(annealing_scheduler_config,
        #                                                                      diffusion_scheduler_config)
        self.annealing_scheduler = Scheduler(**annealing_scheduler_config)
        self.diffusion_scheduler_config = diffusion_scheduler_config
        self.mapga_config = mapga_config
        # self.annealing_sigmas = get_exponential_decay_scheduler(**annealing_scheduler_config)
    
    @torch.no_grad()
    def inference(self, observation, num_samples=1, batch_size=1, verbose=True):
        """
            Samples using the MAP-GA method.

            Parameters:
                operator (nn.Module): Operator module.
                measurement (torch.Tensor): Measurement tensor.
                evaluator (Evaluator): Evaluation function.
                record (bool): Whether to record the trajectory.
                verbose (bool): Whether to display progress bar.
                **kwargs:
                    gt (torch.Tensor): reference ground truth data, only for evaluation

            Returns:
                torch.Tensor: The final sampled state.
        """
        assert not (num_samples > 1 and batch_size > 1)
        if num_samples > 1:
            observation = observation.repeat(num_samples, 1, 1, 1)
        device = self.forward_op.device
        num_steps = self.annealing_scheduler.num_steps
        # num_steps = len(self.annealing_sigmas)
        pbar = tqdm.trange(self.annealing_scheduler.num_steps) if verbose else range(self.annealing_scheduler.num_steps)
        xt = torch.randn(max(num_samples, batch_size), self.net.img_channels, self.net.img_resolution, self.net.img_resolution, device=device) * self.annealing_scheduler.sigma_max
        k = 0
        for step in pbar:
            # sigma = self.annealing_sigmas[step]
            # print(sigma)
            sigma = self.annealing_scheduler.sigma_steps[step]
            sigma_next = self.annealing_scheduler.sigma_steps[step + 1]
            # print(sigma)
            # 1. reverse diffusion
            
            # xt = gd(xt, self.forward_op, observation, sigma=sigma)
            diffusion_scheduler = Scheduler(**self.diffusion_scheduler_config, sigma_max=sigma)
            sampler = DiffusionSampler(diffusion_scheduler)
            
            #################################################################################################
            with torch.enable_grad():
                for _ in range(self.mapga_config.iner_steps):
                    xt = xt.detach().requires_grad_(True)
                    x0hat = self.net(xt, torch.as_tensor(sigma).to(xt.device))
                    # x0hat = sampler.sample(self.net, xt, SDE=False, verbose=False)
                    grad_likelihood = mapga(self.forward_op, x0hat, observation,sigma_eps=self.mapga_config.sigma_eps)
                    loss = (grad_likelihood.detach() * x0hat).sum()
                    grad = torch.autograd.grad(loss, xt, retain_graph=True)[0]
                    xt = xt.detach() + self.mapga_config.grad_lambda * grad
            x0y = self.net(xt, torch.as_tensor(sigma).to(xt.device))
            loss = torch.norm(x0y.detach() - x0hat)**2
            xt = x0y.detach() + sigma_next * torch.randn_like(xt)
                
            
           
            k = k+1
            pbar.set_description(f'Iteration {step + 1}/{num_steps}. Avg. Error: {loss.sqrt().mean().cpu().item()}')
        return xt
