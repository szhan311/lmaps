import numpy as np
import torch
import wandb
from tqdm import tqdm

from .base import Algo
from utils.scheduler import Scheduler


class DMAP(Algo):
    """
    Diffusion Maximize a Posterior (DMAP) adapted to the EDM-style scheduler used
    in this repository.

    The algorithm follows the core idea from Xu et al. (ICLR 2025): after each
    stochastic reverse step, perform multiple data-consistency refinements and
    project the refined state back onto the noise sphere induced by that step.
    """

    def __init__(
        self,
        net,
        forward_op,
        diffusion_scheduler_config,
        guidance_scale,
        inner_steps=2,
        sde=True,
        eps=1e-8,
    ):
        super(DMAP, self).__init__(net, forward_op)
        self.scale = guidance_scale
        self.scheduler = Scheduler(**diffusion_scheduler_config)
        self.inner_steps = inner_steps
        self.sde = sde
        self.eps = eps

    def _measurement_norm_grad(self, x_t, observation, step_idx):
        eval_step = min(step_idx + 1, self.scheduler.num_steps - 1)
        sigma = self.scheduler.sigma_steps[eval_step]
        scaling = self.scheduler.scaling_steps[eval_step]

        x_t = x_t.detach().requires_grad_(True)
        denoised = self.net(
            x_t / scaling,
            torch.as_tensor(sigma, device=x_t.device, dtype=x_t.dtype),
        )

        measurement_grad = self.forward_op.gradient(denoised, observation)
        loss_scale = self.forward_op.loss(denoised, observation).detach()
        norm_grad = torch.autograd.grad(denoised, x_t, grad_outputs=measurement_grad)[0]

        view_shape = (-1,) + (1,) * (norm_grad.ndim - 1)
        norm_grad = norm_grad * 0.5 / loss_scale.clamp_min(self.eps).sqrt().view(view_shape)
        return norm_grad.detach(), loss_scale

    def inference(self, observation, num_samples=1, **kwargs):
        device = self.forward_op.device
        if num_samples > 1 and observation.shape[0] == 1:
            repeat_dims = [num_samples] + [1] * (observation.ndim - 1)
            observation = observation.repeat(*repeat_dims)

        x_next = torch.randn(
            num_samples,
            self.net.img_channels,
            self.net.img_resolution,
            self.net.img_resolution,
            device=device,
        ) * self.scheduler.sigma_max

        state_dim = int(np.prod(x_next.shape[1:]))
        pbar = tqdm(range(self.scheduler.num_steps))

        for i in pbar:
            x_cur = x_next.detach()
            sigma = self.scheduler.sigma_steps[i]
            factor = self.scheduler.factor_steps[i]
            scaling_factor = self.scheduler.scaling_factor[i]
            scaling = self.scheduler.scaling_steps[i]

            denoised = self.net(
                x_cur / scaling,
                torch.as_tensor(sigma, device=x_cur.device, dtype=x_cur.dtype),
            )
            score = (denoised - x_cur / scaling) / sigma**2 / scaling

            if self.sde:
                x_mean = x_cur * scaling_factor + factor * score
                x_proj = x_mean + np.sqrt(factor) * torch.randn_like(x_cur)
            else:
                x_mean = x_cur * scaling_factor + factor * score * 0.5
                x_proj = x_mean

            loss_scale = self.forward_op.loss(denoised, observation).detach()
            radius = np.sqrt(max(factor, 0.0) * state_dim) if self.sde else 0.0
            x_center = x_mean.detach()

            for _ in range(self.inner_steps):
                norm_grad, loss_scale = self._measurement_norm_grad(x_proj, observation, i)
                x_star = x_proj - norm_grad * self.scale

                if radius > 0:
                    delta = x_star - x_center
                    delta_norm = delta.flatten(start_dim=1).norm(dim=1, keepdim=True)
                    delta_norm = delta_norm.clamp_min(self.eps).view(-1, 1, 1, 1)
                    x_proj = x_center + delta / delta_norm * radius
                else:
                    x_proj = x_star

            x_next = x_proj.detach()
            avg_loss = loss_scale.mean()
            pbar.set_description(
                f"Iteration {i + 1}/{self.scheduler.num_steps}. Data fitting loss: {torch.sqrt(avg_loss)}"
            )
            if wandb.run is not None:
                wandb.log({"data_fitting_loss": torch.sqrt(avg_loss)}, step=i)

        return x_next
