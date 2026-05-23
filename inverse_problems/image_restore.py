from abc import ABC, abstractmethod
import numpy as np
import scipy
import yaml
from torch.autograd import grad

import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
import torch.nn as nn

from typing import List, Optional
from .base import BaseOperator
from .motionblur.motionblur import Kernel
from .jpeg.jpeg_torch import jpeg_decode, jpeg_encode
from .DiffJPEG.DiffJPEG import DiffJPEG

class ImageOperator(BaseOperator):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.unnorm_shift = 1
        self.unnorm_scale = 0.5
        

# helper functions for implementing the operators
class Blurkernel(nn.Module):
    def __init__(self, blur_type='gaussian', kernel_size=31, std=3.0, device=None):
        super().__init__()
        self.blur_type = blur_type
        self.kernel_size = kernel_size
        self.std = std
        self.device = device
        self.seq = nn.Sequential(
            nn.ReflectionPad2d(self.kernel_size // 2),
            nn.Conv2d(3, 3, self.kernel_size, stride=1, padding=0, bias=False, groups=3)
        )

        self.weights_init()

    def forward(self, x):
        return self.seq(x)

    def weights_init(self):
        if self.blur_type == "gaussian":
            n = np.zeros((self.kernel_size, self.kernel_size))
            n[self.kernel_size // 2, self.kernel_size // 2] = 1
            k = scipy.ndimage.gaussian_filter(n, sigma=self.std)
            k = torch.from_numpy(k)
            self.k = k
            for name, f in self.named_parameters():
                f.data.copy_(k)
        elif self.blur_type == "motion":
            k = Kernel(size=(self.kernel_size, self.kernel_size), intensity=self.std).kernelMatrix
            k = torch.from_numpy(k)
            self.k = k
            for name, f in self.named_parameters():
                f.data.copy_(k)

    def update_weights(self, k):
        if not torch.is_tensor(k):
            k = torch.from_numpy(k).to(self.device)
        for name, f in self.named_parameters():
            f.data.copy_(k)

    def get_kernel(self):
        return self.k

def roll_one_dim(x: torch.Tensor, shift: int, dim: int) -> torch.Tensor:
    """
    Similar to roll but for only one dim.
    Args:
        x: A PyTorch tensor.
        shift: Amount to roll.
        dim: Which dimension to roll.
    Returns:
        Rolled version of x.
    """
    shift = shift % x.size(dim)
    if shift == 0:
        return x

    left = x.narrow(dim, 0, x.size(dim) - shift)
    right = x.narrow(dim, x.size(dim) - shift, shift)

    return torch.cat((right, left), dim=dim)


def roll(
    x: torch.Tensor,
    shift: List[int],
    dim: List[int],
) -> torch.Tensor:
    """
    Similar to np.roll but applies to PyTorch Tensors.
    Args:
        x: A PyTorch tensor.
        shift: Amount to roll.
        dim: Which dimension to roll.
    Returns:
        Rolled version of x.
    """
    if len(shift) != len(dim):
        raise ValueError("len(shift) must match len(dim)")

    for (s, d) in zip(shift, dim):
        x = roll_one_dim(x, s, d)

    return x

def fftshift(x: torch.Tensor, dim: Optional[List[int]] = None) -> torch.Tensor:
    """
    Similar to np.fft.fftshift but applies to PyTorch Tensors
    Args:
        x: A PyTorch tensor.
        dim: Which dimension to fftshift.
    Returns:
        fftshifted version of x.
    """
    if dim is None:
        # this weird code is necessary for toch.jit.script typing
        dim = [0] * (x.dim())
        for i in range(1, x.dim()):
            dim[i] = i

    # also necessary for torch.jit.script
    shift = [0] * len(dim)
    for i, dim_num in enumerate(dim):
        shift[i] = x.shape[dim_num] // 2

    return roll(x, shift, dim)


def ifftshift(x: torch.Tensor, dim: Optional[List[int]] = None) -> torch.Tensor:
    """
    Similar to np.fft.ifftshift but applies to PyTorch Tensors
    Args:
        x: A PyTorch tensor.
        dim: Which dimension to ifftshift.
    Returns:
        ifftshifted version of x.
    """
    if dim is None:
        # this weird code is necessary for toch.jit.script typing
        dim = [0] * (x.dim())
        for i in range(1, x.dim()):
            dim[i] = i

    # also necessary for torch.jit.script
    shift = [0] * len(dim)
    for i, dim_num in enumerate(dim):
        shift[i] = (x.shape[dim_num] + 1) // 2

    return roll(x, shift, dim)


def fft2c_new(data: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    """
    Apply centered 2 dimensional Fast Fourier Transform.
    Args:
        data: Complex valued input data containing at least 3 dimensions:
            dimensions -3 & -2 are spatial dimensions and dimension -1 has size
            2. All other dimensions are assumed to be batch dimensions.
        norm: Normalization mode. See ``torch.fft.fft``.
    Returns:
        The FFT of the input.
    """
    if not data.shape[-1] == 2:
        raise ValueError("Tensor does not have separate complex dim.")

    data = ifftshift(data, dim=[-3, -2])
    data = torch.view_as_real(
        torch.fft.fftn(  # type: ignore
            torch.view_as_complex(data), dim=(-2, -1), norm=norm
        )
    )
    data = fftshift(data, dim=[-3, -2])

    return data

def random_sq_bbox(img, mask_shape, image_size=256, margin=(16, 16)):
    """Generate a random sqaure mask for inpainting
    """
    B, C, H, W = img.shape
    h, w = mask_shape
    margin_height, margin_width = margin
    maxt = image_size - margin_height - h
    maxl = image_size - margin_width - w

    # bb
    t = np.random.randint(margin_height, maxt)
    l = np.random.randint(margin_width, maxl)

    # make mask
    mask = torch.ones([B, C, H, W], device=img.device)
    mask[..., t:t + h, l:l + w] = 0

    return mask, t, t + h, l, l + w


class mask_generator:
    def __init__(self, mask_type, mask_len_range=None, mask_prob_range=None,
                 image_size=256, margin=(32, 32)):
        """
        (mask_len_range): given in (min, max) tuple.
        Specifies the range of box size in each dimension
        (mask_prob_range): for the case of random masking,
        specify the probability of individual pixels being masked
        """
        assert mask_type in ['box', 'random', 'both', 'extreme']
        self.mask_type = mask_type
        self.mask_len_range = mask_len_range
        self.mask_prob_range = mask_prob_range
        self.image_size = image_size
        self.margin = margin

    def _retrieve_box(self, img):
        l, h = self.mask_len_range
        l, h = int(l), int(h)
        mask_h = np.random.randint(l, h)
        mask_w = np.random.randint(l, h)
        mask, t, tl, w, wh = random_sq_bbox(img,
                                            mask_shape=(mask_h, mask_w),
                                            image_size=self.image_size,
                                            margin=self.margin)
        return mask, t, tl, w, wh

    def _retrieve_random(self, img):
        total = self.image_size ** 2
        # random pixel sampling
        l, h = self.mask_prob_range
        prob = np.random.uniform(l, h)
        mask_vec = torch.ones([1, self.image_size * self.image_size])
        samples = np.random.choice(self.image_size * self.image_size, int(total * prob), replace=False)
        mask_vec[:, samples] = 0
        mask_b = mask_vec.view(1, self.image_size, self.image_size)
        mask_b = mask_b.repeat(3, 1, 1)
        mask = torch.ones_like(img, device=img.device)
        mask[:, ...] = mask_b
        return mask

    def __call__(self, img):
        if self.mask_type == 'random':
            mask = self._retrieve_random(img)
            return mask
        elif self.mask_type == 'box':
            mask, t, th, w, wl = self._retrieve_box(img)
            return mask
        elif self.mask_type == 'extreme':
            mask, t, th, w, wl = self._retrieve_box(img)
            mask = 1. - mask
            return mask

class Denoise(ImageOperator):
    def __init__(self, **kwargs):
        super(Denoise, self).__init__(**kwargs)
    
    def forward(self, data):
        return data


class SuperResolution(ImageOperator):
    def __init__(self, in_resolution: int, scale_factor: int, **kwargs):
        super(SuperResolution, self).__init__(**kwargs)
        self.out_resolution = in_resolution // scale_factor

    def forward(self, data, # data: (batch_size, channel, height, width)
                **kwargs):
        down_sampled = TF.resize(data, size=self.out_resolution, interpolation=InterpolationMode.BICUBIC, antialias=True)
        return down_sampled


class GaussialBlur(ImageOperator):
    def __init__(self, kernel_size, intensity, **kwargs):
        super(GaussialBlur, self).__init__(**kwargs)
        self.kernel_size = kernel_size
        self.conv = Blurkernel(blur_type='gaussian',
                               kernel_size=kernel_size,
                               std=intensity,
                               device=self.device).to(self.device)
        self.kernel = self.conv.get_kernel()
        self.conv.update_weights(self.kernel.type(torch.float32))

    def forward(self, data, **kwargs):
        return self.conv(data)


class Inpainting(ImageOperator):
    '''This operator get pre-defined mask and return masked image.'''
    def __init__(self, mask_type, mask_len_range=None, mask_prob_range=None, resolution=256, **kwargs):
        super(Inpainting, self).__init__(**kwargs)
        margin = resolution // 8
        # self.unnorm_shift = 1
        # self.unnorm_scale = 0.5
        self.mask_gen = mask_generator(mask_type, mask_len_range, mask_prob_range, resolution, margin=(margin, margin))
        self.mask = self.mask_gen(torch.zeros(1, 3, resolution, resolution, device=self.device))
        self.mask = self.mask[0:1, 0:1, :, :]
    
    def forward(self, data, **kwargs):
        if self.mask.device != data.device:
            self.mask = self.mask.to(data.device)
        return data * self.mask
    
    # Utils for linear operators
    # A = UMSV^T, where M is a 0/1 mask matrix and S is a diagonal matrix
    def Vt(self, data):
        # input: x, return: V^T x
        return data

    @property
    def M(self):
        # return M
        return self.mask[0].repeat(3,1,1)
    
    @property
    def S(self):
        # return S
        return torch.ones_like(self.M)
    
    def Ut(self, y):
        # input: y, return: U^T y
        return y
    
    def V(self, x):
        # input: x, return: V x
        return x
    
    def pseudo_inverse(self, y):
        # input: y, return: A^{-1} y
        return self.V(self.M * self.Ut(y))




class MotionBlur(ImageOperator):
    def __init__(self, kernel_size, intensity, device='cuda', sigma_noise=0.05):
        super().__init__()
        self.sigma_noise = sigma_noise
        self.device = device
        self.kernel_size = kernel_size
        self.conv = Blurkernel(blur_type='motion',
                               kernel_size=kernel_size,
                               std=intensity,
                               device=device).to(device)  # should we keep this device term?

        self.kernel = Kernel(size=(kernel_size, kernel_size), intensity=intensity)
        kernel = torch.tensor(self.kernel.kernelMatrix, dtype=torch.float32)
        self.conv.update_weights(kernel)
        self.conv.requires_grad_(False)

    def forward(self, data):
        # A^T * A
        return self.conv(data)

# ----------------- Nonlinear Operators ----------------- #

class PhaseRetrieval(ImageOperator):
    def __init__(self, oversample=0.0, resolution=64, sigma_noise=0.05, device='cuda'):
        super(PhaseRetrieval, self).__init__()
        self.sigma_noise=sigma_noise
        self.device=device
        self.pad = int((oversample / 8.0) * resolution)
        
    def forward(self, data):
        data = data * 0.5 + 0.5  # [-1, 1] -> [0, 1]
        x = F.pad(data, (self.pad, self.pad, self.pad, self.pad))
        if not torch.is_complex(x):
            x = x.type(torch.complex64)
        fft2_m = torch.view_as_complex(fft2c_new(torch.view_as_real(x)))
        amplitude = fft2_m.abs()
        return amplitude
    
    def reverse(self, x0, y):
        
        # preprocess x0
        x0 = x0 * 0.5 + 0.5 # [0, 1]
        
        for i in range(600):
            x0 = F.pad(x0, (self.pad, self.pad, self.pad, self.pad))
            if not torch.is_complex(x0):
                x0 = x0.type(torch.complex64)
            # x0 fft
            x0_fft2_m = torch.view_as_complex(fft2c_new(torch.view_as_real(x0)))
            
            x0_phase = torch.angle(x0_fft2_m)
            x0_amp = x0_fft2_m.abs()
            
            # mix amp
            amp_mixed = 0.98 * y + 0.02 * x0_amp
            # amp_mixed = y
            
            # corrected ft
            corrected_ft = amp_mixed * torch.exp(1j * x0_phase)

            # ifft
            x0 = ifft2_m(corrected_ft).abs()

            # Remove the padding and rescale back to the original [-1,1] range.
            x0 = self.undo_padding(x0, self.pad, self.pad, self.pad, self.pad)
            x0 = torch.clip(x0, 0, 1)
        return x0 * 2 - 1
    
    def undo_padding(self, tensor, pad_left, pad_right, pad_top, pad_bottom):
        # Assuming 'tensor' is the 4D tensor
        # 'pad_left', 'pad_right', 'pad_top', 'pad_bottom' are the padding values
        if tensor.dim() != 4:
            raise ValueError("Input tensor should have 4 dimensions.")
        return tensor[:, :, pad_top : -pad_bottom, pad_left : -pad_right]
    
    # @torch.no_grad()
    # def gradient(self, x, y, return_loss=False):
    #     loss = self.loss(x, y).sum()
    #     pred_grad = x - self.reverse(x, y)
    #     if return_loss:
    #         return pred_grad, loss
    #     else:
    #         return pred_grad

# class NonlinearBlur(ImageOperator):
#     def __init__(self, opt_yml_path, device='cuda', sigma_noise=0.05):
#         super().__init__()
#         self.sigma_noise = sigma_noise
#         self.device = device
#         self.blur_model = self.prepare_nonlinear_blur_model(opt_yml_path)
#         self.blur_model.requires_grad_(False)

#         np.random.seed(0)
#         kernel_np = np.random.randn(1, 512, 2, 2) * 1.2
#         random_kernel = (torch.from_numpy(kernel_np)).float().to(self.device)
#         self.random_kernel = random_kernel

#     def prepare_nonlinear_blur_model(self, opt_yml_path):
#         from .bkse.models.kernel_encoding.kernel_wizard import KernelWizard

#         with open(opt_yml_path, "r") as f:
#             opt = yaml.safe_load(f)["KernelWizard"]
#             model_path = opt["pretrained"]
#         blur_model = KernelWizard(opt)
#         blur_model.eval()
#         blur_model.load_state_dict(torch.load(model_path))
#         blur_model = blur_model.to(self.device)
#         self.random_kernel = torch.randn(1, 512, 2, 2).to(self.device) * 1.2
#         return blur_model

#     def call_old(self, data):
#         # random_kernel = torch.randn(1, 512, 2, 2).to(self.device) * 1.2
#         data = (data + 1.0) / 2.0  # [-1, 1] -> [0, 1]
#         blurred = []
#         for i in range(data.shape[0]):
#             single_blurred = self.blur_model.adaptKernel(data[i:i + 1], kernel=self.random_kernel)
#             blurred.append(single_blurred)
#         blurred = torch.cat(blurred, dim=0)
#         blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]
#         return blurred

#     def forward(self, data):
#         data = (data + 1.0) / 2.0  # [-1, 1] -> [0, 1]

#         random_kernel = self.random_kernel.repeat(data.shape[0], 1, 1, 1)
#         blurred = self.blur_model.adaptKernel(data, kernel=random_kernel)
#         blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]

#         # blurred = []
#         # for i in range(data.shape[0]):
#         #     single_blurred = self.blur_model.adaptKernel(data[i:i + 1], kernel=self.random_kernel)
#         #     blurred.append(single_blurred)
#         # blurred = torch.cat(blurred, dim=0)
#         # blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]
#         return blurred
    
#     # def loss(self, pred, observation, tv_weight=0.1):
#     #     recon = self.forward(pred)
#     #     data_fidelity =(recon - observation).square().flatten(start_dim=1).sum(dim=1)
#     #     if tv_weight > 0:
#     #             tv = (pred[..., :-1] - pred[..., 1:]).abs().sum() + \
#     #                  (pred[..., :-1, :] - pred[..., 1:, :]).abs().sum()
#     #             loss = data_fidelity + tv_weight * tv
#     #     else:
#     #         loss = data_fidelity
#     #     return loss
    
class NonlinearBlur(ImageOperator):
    def __init__(self, opt_yml_path, device='cuda', sigma_noise=0.05):
        super().__init__()
        self.device = device
        self.sigma_noise=sigma_noise
        self.blur_model = self.prepare_nonlinear_blur_model(opt_yml_path)
        self.blur_model.requires_grad_(False)

        np.random.seed(0)
        kernel_np = np.random.randn(1, 512, 2, 2) * 1.2
        random_kernel = (torch.from_numpy(kernel_np)).float().to(self.device)
        self.random_kernel = random_kernel

    def prepare_nonlinear_blur_model(self, opt_yml_path):
        from .bkse.models.kernel_encoding.kernel_wizard import KernelWizard

        with open(opt_yml_path, "r") as f:
            opt = yaml.safe_load(f)["KernelWizard"]
            model_path = opt["pretrained"]
        blur_model = KernelWizard(opt)
        blur_model.eval()
        blur_model.load_state_dict(torch.load(model_path))
        blur_model = blur_model.to(self.device)
        self.random_kernel = torch.randn(1, 512, 2, 2).to(self.device) * 1.2
        return blur_model

    def call_old(self, data):
        # random_kernel = torch.randn(1, 512, 2, 2).to(self.device) * 1.2
        data = (data + 1.0) / 2.0  # [-1, 1] -> [0, 1]
        blurred = []
        for i in range(data.shape[0]):
            single_blurred = self.blur_model.adaptKernel(data[i:i + 1], kernel=self.random_kernel)
            blurred.append(single_blurred)
        blurred = torch.cat(blurred, dim=0)
        blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]
        return blurred

    def forward(self, data):
        data = (data + 1.0) / 2.0  # [-1, 1] -> [0, 1]
        # random_kernel = torch.randn(1, 512, 2, 2).to(self.device) * 1.2
        random_kernel = self.random_kernel.repeat(data.shape[0], 1, 1, 1)
        blurred = self.blur_model.adaptKernel(data, kernel=random_kernel)
        blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]
        return blurred
        

# ----------------- Non-differentiable Operators ----------------- #
class HighDynamicRange(ImageOperator):
    def __init__(self, device='cuda', scale=2, sigma_noise=0.05):
        super().__init__()
        self.sigma_noise = sigma_noise
        self.device = device
        self.scale = scale

    def forward(self, data):
        return torch.clip((data * self.scale), -1, 1)
    
    def gradient(self, pred, observation, return_loss=False):
        pred_tmp = pred.clone().detach().requires_grad_(True)
        # observation = torch.clip(observation, -1, 1)
        loss = self.loss(pred_tmp, observation).sum()
        noise_amplitude = 0.2 / self.scale
        noise = (torch.rand_like(pred) - 0.5) * 2 * noise_amplitude
        pred_grad = grad(loss, pred_tmp)[0] + noise
        if return_loss:
            return pred_grad, loss
        else:
            return pred_grad
    
class JPEG(ImageOperator):
    def __init__(self, qf=5, sigma_noise=0, device='cuda'):
        super().__init__()
        self.sigma_noise = sigma_noise
        self.device=device
        self.qf = qf

    def A(self, image):
        degraded_image = jpeg_decode(jpeg_encode(image, self.qf), self.qf)
        return degraded_image
    
    def forward(self, x):
        assert len(x.shape) == 4
        b, c, w, h = x.shape
        return self.A(x).reshape(b, c, w, h)
    
    def reverse(self, x):
        return x

    # def loss(self, pred, observation, **kwargs):
    #     operator = DiffJPEG(
    #         height=256, width=256, differentiable=True, quality=self.qf
    #     ).to(self.device)
    #     return (operator.forward(pred) - observation).square().flatten(start_dim=1).sum(dim=1)
    
        
    def gradient(self, x, y, return_loss=False):
        '''
        This is pseudo-gradient
        '''
        loss = self.loss(x, y).sum()
        pred_grad = self.forward(x) - y
        if return_loss:
            return pred_grad, loss
        else:
            return pred_grad

class Quantization(ImageOperator):
    def __init__(self, n_bits = 2, sigma_noise = 0, device='cuda'):
        super().__init__()
        self.n_bits = n_bits
        self.device = device
        self.sigma_noise = sigma_noise
    
    def forward(self, x):
        x = torch.floor(x * (2 ** self.n_bits - 1) + 0.5) / (2 ** self.n_bits - 1)
        return x
    
    def reverse(self, x):
        return x

    def gradient(self, x, y, return_loss=False):
        loss = self.loss(x, y).sum()
        pred_grad = self.forward(x) - y
        if return_loss:
            return pred_grad, loss
        else:
            return pred_grad
        

# fft utils
import torch
from torch.fft  import fftshift, ifftshift

def fft2c_new(data: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    """
    Apply centered 2 dimensional Fast Fourier Transform.
    Args:
        data: Complex valued input data containing at least 3 dimensions:
            dimensions -3 & -2 are spatial dimensions and dimension -1 has size
            2. All other dimensions are assumed to be batch dimensions.
        norm: Normalization mode. See ``torch.fft.fft``.
    Returns:
        The FFT of the input.
    """
    if not data.shape[-1] == 2:
        raise ValueError("Tensor does not have separate complex dim.")
    
    data = ifftshift(data, dim=[-3, -2])
    data = torch.view_as_real(torch.fft.fftn(torch.view_as_complex(data), dim=(-2, -1), norm=norm))
    data = fftshift(data, dim=[-3, -2])

    return data


def ifft2c_new(data: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    """
    Apply centered 2-dimensional Inverse Fast Fourier Transform.
    Args:
        data: Complex valued input data containing at least 3 dimensions:
            dimensions -3 & -2 are spatial dimensions and dimension -1 has size
            2. All other dimensions are assumed to be batch dimensions.
        norm: Normalization mode. See ``torch.fft.ifft``.
    Returns:
        The IFFT of the input.
    """
    if not data.shape[-1] == 2:
        raise ValueError("Tensor does not have separate complex dim.")

    data = ifftshift(data, dim=[-3, -2])
    data = torch.view_as_real(
        torch.fft.ifftn(  # type: ignore
            torch.view_as_complex(data), dim=(-2, -1), norm=norm
        )
    )
    data = fftshift(data, dim=[-3, -2])

    return data


def fft2_m(x):
  """ FFT for multi-coil """
  if not torch.is_complex(x):
      x = x.type(torch.complex64)
  return torch.view_as_complex(fft2c_new(torch.view_as_real(x)))


def ifft2_m(x):
  """ IFFT for multi-coil """
  if not torch.is_complex(x):
      x = x.type(torch.complex64)
  return torch.view_as_complex(ifft2c_new(torch.view_as_real(x)))