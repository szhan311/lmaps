import torch
import tqdm
from .base import Algo
import numpy as np
from utils.scheduler import Scheduler
from utils.diffusion import DiffusionSampler
import torch.nn.functional as F




# def get_lr(ratio):
#         """
#             Computes the learning rate based on the given ratio.
#         """
#         p = 1
#         multiplier = (1 ** (1 / p) + ratio * (self.lr_min_ratio ** (1 / p) - 1 ** (1 / p))) ** p
#         return multiplier * self.lr



class GradientDescent:
    """
        Gradient descent
    """

    def __init__(self, num_steps, lr, thre=0.01, lr_decay_rate=1, boot=0, rho=1):
        super().__init__()
        self.num_steps = num_steps
        self.lr = lr
        self.thre = thre
        self.lr_decay_rate = lr_decay_rate
        self.boot=boot
        self.rho=rho

    def sample(self, x0hat, operator, measurement, sigma, verbose=False):
        ratio = sigma / (sigma + self.thre + 1e-6)
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        lr = self.lr
        x0hat = x0hat.detach()
        x = x0hat.clone().detach().requires_grad_(True)
        optimizer = torch.optim.SGD([x], lr)
        for _ in pbar:
            optimizer.zero_grad()

            gradient = operator.gradient(x, measurement)/ 2 * self.rho * ratio
            gradient += (x - x0hat) * (1 - ratio)
            x.grad = gradient

            optimizer.step()

            # early stopping with NaN
            if torch.isnan(x).any():
                return torch.zeros_like(x)

        return x.detach()


    
@torch.no_grad()
def lmaps(x0hat, operator, measurement, sigma=1, num_steps = 10, lr = 1, thre=0.05, lr_decay_rate=0.95, boot = 0, rho = 1, noise_cal=False, alpha_t=1):
    '''
    alpha_t = 1; for VP model.
    '''
    # ratio = thre * sigma ** 2 / (1 + thre * sigma ** 2)
    ratio = sigma ** 2 / (sigma ** 2 + thre ** 2 + 1e-6)
    # lr = 0.05
    x = (x0hat.clone().detach() + boot * torch.randn_like(x0hat)).requires_grad_(True)
    # loss_before = operator.loss(x, measurement).sum()
    # lr = torch.tensor([lr])
    optimizer = torch.optim.SGD([x], lr)
    # optimizer = torch.optim.Adam([x], lr)
    for i in range(num_steps):
        optimizer.zero_grad()
        with torch.enable_grad():
            gradient = operator.gradient(x, measurement) * 0.5 * rho * ratio
            # gradient = operator.gradient(x, measurement) / 2 * k * sigma ** 2
        gradient += (x - x0hat) * (1 - ratio)
        x.grad = gradient
        optimizer.step()
        lr = lr * lr_decay_rate
    noise = torch.randn_like(x) * sigma
    return x.detach(), noise.detach()



class LMAPS(Algo):
    """
        Local MAP Sampling with gradient-based inner optimization.
    """
    def __init__(self, net, forward_op, annealing_scheduler_config={}, diffusion_scheduler_config={}, gd_config={}):
        """
            Initializes the LMAPS sampler with the given configurations.

            Parameters:
                net: Diffusion prior.
                forward_op: Inverse-problem forward operator.
                annealing_scheduler_config: Outer noise-level schedule.
                diffusion_scheduler_config: Denoising schedule at each noise level.
                gd_config: Inner local-MAP optimization settings.
        """
        super(LMAPS, self).__init__(net, forward_op)
        self.net = net
        # self.net.eval().requires_grad_(False)
        self.forward_op = forward_op
        # annealing_scheduler_config, diffusion_scheduler_config = self._check(annealing_scheduler_config,
        #                                                                      diffusion_scheduler_config)
        self.annealing_scheduler = Scheduler(**annealing_scheduler_config)
        self.diffusion_scheduler_config = diffusion_scheduler_config
        self.gd_config = gd_config
        # self.gd = GradientDescent(**gd_config)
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
        for step in pbar:
            sigma = self.annealing_scheduler.sigma_steps[step]
            sigma_next = self.annealing_scheduler.sigma_steps[step + 1]
            # 1. reverse diffusion
            diffusion_scheduler = Scheduler(**self.diffusion_scheduler_config, sigma_max=sigma)
            sampler = DiffusionSampler(diffusion_scheduler)
            # 2. alignment
            x0hat = sampler.sample(self.net, xt, SDE=False, verbose=False)
            x0y, noise = lmaps(x0hat, self.forward_op, observation, sigma_next, **self.gd_config)
            loss = 0.5 * torch.norm(x0y - x0hat)**2
            xt = x0y.detach() + noise
            
            
            pbar.set_description(f'Iteration {step + 1}/{num_steps}. Avg. Error: {loss.sqrt().mean().cpu().item()}')
        return xt
