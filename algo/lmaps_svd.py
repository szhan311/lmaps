import torch
import tqdm
from .base import Algo
import numpy as np
from utils.scheduler import Scheduler
from utils.diffusion import DiffusionSampler
import torch.nn.functional as F
from utils.helper import has_svd
import torchvision.utils as tu

import os


@torch.no_grad()
def lmaps_svd(operator, x0_pred, y,  sigma=0, rho=1, thre=0.05):
    ratio = sigma ** 2 / (sigma ** 2 + thre ** 2 + 1e-6)
    eta = (1 - ratio) / (rho * ratio)
    # print(eta)
    img_shape = x0_pred.shape
    y = y.reshape(y.shape[0], -1) # shape (bs, m)
    
    x0 = x0_pred.reshape(x0_pred.shape[0], -1) # shape (bs, d)        
    residual = y - operator.A(x0)
    update = operator.A_pinv_plus(residual, eta=eta)
    x_star = x0 + update
    noise = sigma * torch.randn_like(x0_pred)
    return x_star.reshape(img_shape), noise.reshape(img_shape)

# @torch.no_grad()
# def lmaps_svd(operator, x0_pred, y,  sigma=0, rho=1, thre=0.05):
#     img_shape = x0_pred.shape
#     # snr = (a_t / (sigma_next+0.0001)) ** 2
#     # eta_2 = k * snr
    
#     ratio = sigma ** 2 / (sigma ** 2 + thre ** 2 + 1e-6)
#     # eta_2 = 0.001 + (1 - ratio) / (rho * ratio+ 1e-6)
#     factor = (rho * ratio) / (1 - ratio + 1e-3)
#     # print(factor)
#     # print(eta_2)
#     # x0_pred = postprocess(x0_pred)
#     y = y.reshape(y.shape[0], -1) # shape (bs, m)

#     x0_pred = x0_pred.reshape(x0_pred.shape[0], -1) # shape (bs, d)        
#     ut_y = operator.Ut(y)
#     singulars = operator.singulars()  # shape (m,)
    
#     nonzero_idx = singulars.nonzero().flatten()
#     # nonzero_idx = operator.M.nonzero().flatten()
#     # factor = 1 /  eta_2
#     ut_y[:, nonzero_idx] = ut_y[:, nonzero_idx] * factor
#     u_y =  operator.U(ut_y)
#     rhs = x0_pred + operator.At(u_y)
#     Vt_rhs = operator.Vt(rhs) # shape (batch, d)
    
#     singulars = operator.singulars()  # shape (m,)
    
#     nonzero_idx = singulars.nonzero().flatten()
#     factor = 1.0 / (1.0 + singulars[nonzero_idx]**2 * factor)
#     result = Vt_rhs.clone()
#     result[:, nonzero_idx] = Vt_rhs[:, nonzero_idx] * factor
    
#     # Finally, transform back to the original space using V.
#     x0 = operator.V(result)  # shape (batch, d)

#     noise = sigma * torch.randn_like(x0)

    
#     return x0.reshape(img_shape), noise.reshape(img_shape)




class LMAPS_svd(Algo):
    """
        Local MAP Sampling with an SVD-based closed-form update.
    """
    def __init__(self, net, forward_op, annealing_scheduler_config={}, diffusion_scheduler_config={}, lmaps_config={}):
        """
            Initializes the LMAPS sampler with the given configurations.

            Parameters:
                net: Diffusion prior.
                forward_op: Linear inverse-problem forward operator with SVD helpers.
                annealing_scheduler_config: Outer noise-level schedule.
                diffusion_scheduler_config: Denoising schedule at each noise level.
                lmaps_config: Closed-form local-MAP update settings.
        """
        super(LMAPS_svd, self).__init__(net, forward_op)
        # assert has_svd(forward_op), "MAS only works with linear forward operators, which can be decomposed via SVD"
        self.net = net
        # self.net.eval().requires_grad_(False)
        self.forward_op = forward_op
        # annealing_scheduler_config, diffusion_scheduler_config = self._check(annealing_scheduler_config,
        #                                                                      diffusion_scheduler_config)
        self.annealing_scheduler = Scheduler(**annealing_scheduler_config)
        self.diffusion_scheduler_config = diffusion_scheduler_config
        self.lmaps_config = lmaps_config
        # self.annealing_sigmas = get_exponential_decay_scheduler(**annealing_scheduler_config)
    
    @torch.no_grad()
    def inference(self, observation, num_samples=1, batch_size=1, verbose=True):
        """
            Samples using the LMAPS method.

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
            # x0hat = self.net(xt, torch.as_tensor(sigma).to(xt.device))
            x0hat = sampler.sample(self.net, xt, SDE=False, verbose=False)
            x0y, noise = lmaps_svd(self.forward_op, x0hat, observation, sigma_next, **self.lmaps_config)
            loss = torch.norm(x0y.detach() - x0hat)**2
            xt = x0y.detach() + noise
                
            
           
            k = k+1
            pbar.set_description(f'Iteration {step + 1}/{num_steps}. Avg. Error: {loss.sqrt().mean().cpu().item()}')
        return xt
