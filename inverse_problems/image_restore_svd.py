from .base import BaseOperator
import numpy as np
import torch
from torch.nn import functional as F
import os

import scipy

import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from typing import List, Optional
from .base import BaseOperator

def postprocess(x):
    if isinstance(x, list):
        return [torch.clamp((v + 1) / 2, 0.0, 1.0) for v in x]
    else:
        return torch.clamp((x + 1) / 2, 0.0, 1.0)


def preprocess(x):
    return torch.clamp(x * 2 - 1, -1.0, 1.0)

class A_functions(BaseOperator):
    def __init__(self):
        super().__init__()
        self.unnorm_shift = 1
        self.unnorm_scale = 0.5
    
    def A(self, vec):
        """
        Multiplies the input vector by A
        """
        temp = self.Vt(vec)
        singulars = self.singulars()
        return self.U(singulars * temp[:, : singulars.shape[0]])
    
    def At(self, vec):
        """
        Multiplies the input vector by A transposed
        """
        temp = self.Ut(vec)
        singulars = self.singulars()
        return self.V(self.add_zeros(singulars * temp[:, : singulars.shape[0]]))
    
    def A_inv(self, vec):
        """
        Multiplies the input vector by the pseudo inverse of A
        """
        temp = self.Ut(vec)  # (b, m) - > (b, m)
        singulars = self.singulars()  # (mxm, )
        # temp[:, :singulars.shape[0]] = temp[:, :singulars.shape[0]] / singulars
        nonzero_idx = singulars.nonzero().flatten()
        temp[:, nonzero_idx] = temp[:, nonzero_idx] / singulars[nonzero_idx]

        return self.V(self.add_zeros(temp))
    
    def A_pinv_plus(self, vec, eta = 0.9):
        """
        Multiplies the input vector by the pseudo inverse of H
        """
        temp = self.Ut(vec)  # (b, m) - > (b, m)
        
        singulars = self.singulars()  # (mxm, )
        # temp[:, :singulars.shape[0]] = temp[:, :singulars.shape[0]] / singulars
        nonzero_idx = singulars.nonzero().flatten()
        factor = 1 /  (singulars[nonzero_idx]**2 + eta)
        temp[:, nonzero_idx] = temp[:, nonzero_idx] * factor
        temp2 = self.U(temp)

        return self.At(temp2)

class SuperResolution(A_functions):
    def mat_by_img(self, M, v, dim):
        return torch.matmul(M, v.reshape(v.shape[0] * self.channels, dim,
                        dim)).reshape(v.shape[0], self.channels, M.shape[0], dim)

    def img_by_mat(self, v, M, dim):
        return torch.matmul(v.reshape(v.shape[0] * self.channels, dim,
                        dim), M).reshape(v.shape[0], self.channels, dim, M.shape[1])

    def __init__(self, scale_factor, in_resolution = 256, channels = 3, sigma_noise = 0.0, device = 'cuda'):
        super().__init__()
        self.img_dim = in_resolution
        self.channels = channels
        self.sigma_noise = sigma_noise
        self.ratio = scale_factor
        small_dim = in_resolution // scale_factor
        self.device=device
        self.small_dim = small_dim
        stride = scale_factor
        
        def bicubic_kernel(x, a=-0.5):
            if abs(x) <= 1:
                return (a + 2)*abs(x)**3 - (a + 3)*abs(x)**2 + 1
            elif 1 < abs(x) and abs(x) < 2:
                return a*abs(x)**3 - 5*a*abs(x)**2 + 8*a*abs(x) - 4*a
            else:
                return 0
        k = np.zeros((scale_factor * 4))
        for i in range(scale_factor * 4):
            x = (1/scale_factor)*(i- np.floor(scale_factor*4/2) +0.5)
            k[i] = bicubic_kernel(x)
        k = k / np.sum(k)
        kernel = torch.from_numpy(k).float().to(device)
        kernel = kernel / kernel.sum()
        #build 1D conv matrix
        H_small = torch.zeros(small_dim, in_resolution, device=device)
        for i in range(stride//2, in_resolution + stride//2, stride):
            for j in range(i - kernel.shape[0]//2, i + kernel.shape[0]//2):
                j_effective = j
                #reflective padding
                if j_effective < 0: j_effective = -j_effective-1
                if j_effective >= in_resolution: j_effective = (in_resolution - 1) - (j_effective - in_resolution)
                #matrix building
                H_small[i // stride, j_effective] += kernel[j - i + kernel.shape[0]//2]
        #get the svd of the 1D conv
        self.U_small, self.singulars_small, self.V_small = torch.svd(H_small, some=False)
        ZERO = 3e-2
        self.singulars_small[self.singulars_small < ZERO] = 0
        #calculate the singular values of the big matrix
        self._singulars = torch.matmul(self.singulars_small.reshape(small_dim, 1), self.singulars_small.reshape(1, small_dim)).reshape(small_dim**2)
        #permutation for matching the singular values. See P_1 in Appendix D.5.
        self._perm = torch.Tensor([self.img_dim * i + j for i in range(self.small_dim) for j in range(self.small_dim)] + \
                                  [self.img_dim * i + j for i in range(self.small_dim) for j in range(self.small_dim, self.img_dim)]).to(device).long()

    def V(self, vec):
        #invert the permutation
        temp = torch.zeros(vec.shape[0], self.img_dim**2, self.channels, device=vec.device)
        temp[:, self._perm, :] = vec.clone().reshape(vec.shape[0], self.img_dim**2, self.channels)[:, :self._perm.shape[0], :]
        temp[:, self._perm.shape[0]:, :] = vec.clone().reshape(vec.shape[0], self.img_dim**2, self.channels)[:, self._perm.shape[0]:, :]
        temp = temp.permute(0, 2, 1)
        #multiply the image by V from the left and by V^T from the right
        out = self.mat_by_img(self.V_small, temp, self.img_dim)
        out = self.img_by_mat(out, self.V_small.transpose(0, 1), self.img_dim).reshape(vec.shape[0], -1)
        return out

    def Vt(self, vec):
        #multiply the image by V^T from the left and by V from the right
        temp = self.mat_by_img(self.V_small.transpose(0, 1), vec.clone(), self.img_dim)
        temp = self.img_by_mat(temp, self.V_small, self.img_dim).reshape(vec.shape[0], self.channels, -1)
        #permute the entries
        temp[:, :, :self._perm.shape[0]] = temp[:, :, self._perm]
        temp = temp.permute(0, 2, 1)
        return temp.reshape(vec.shape[0], -1)

    def U(self, vec):
        #invert the permutation
        temp = torch.zeros(vec.shape[0], self.small_dim**2, self.channels, device=vec.device)
        temp[:, :self.small_dim**2, :] = vec.clone().reshape(vec.shape[0], self.small_dim**2, self.channels)
        temp = temp.permute(0, 2, 1)
        #multiply the image by U from the left and by U^T from the right
        out = self.mat_by_img(self.U_small, temp, self.small_dim)
        out = self.img_by_mat(out, self.U_small.transpose(0, 1), self.small_dim).reshape(vec.shape[0], -1)
        return out

    def Ut(self, vec):
        #multiply the image by U^T from the left and by U from the right
        temp = self.mat_by_img(self.U_small.transpose(0, 1), vec.clone(), self.small_dim)
        temp = self.img_by_mat(temp, self.U_small, self.small_dim).reshape(vec.shape[0], self.channels, -1)
        #permute the entries
        temp = temp.permute(0, 2, 1)
        return temp.reshape(vec.shape[0], -1)

    def hpy(self, x):
        return x.reshape(x.shape[0], self.channels, self.small_dim, self.small_dim)
    
    def singulars(self):
        return self._singulars.repeat_interleave(3).reshape(-1)

    @property
    def S(self):
        # Return the singular values Sigma
        singulars = self.singulars()
        nonzero_idx = singulars.nonzero().flatten()
        return singulars[nonzero_idx]
    
    @property
    def M(self):
        # Return a mask for nonzero singular values, M = (Sigma > 1e-3)
        # return (self.singulars().abs() > 1e-3).float()
        return self.singulars().nonzero().flatten()
    
    def add_zeros(self, vec):
        reshaped = vec.clone().reshape(vec.shape[0], -1)
        temp = torch.zeros((vec.shape[0], reshaped.shape[1] * self.ratio**2), device=vec.device)
        temp[:, :reshaped.shape[1]] = reshaped
        return temp
    
    def forward(self, x):
        assert len(x.shape) == 4
        b, c, w, h = x.shape
        _img = self.A(x).reshape(b, c, w // self.ratio, h // self.ratio)
        return _img
    
    def reverse(self, x):
        assert len(x.shape) == 4
        b, c, w, h = x.shape
        _img = self.A_inv(x).reshape(b, c, int(w * self.ratio), int(h * self.ratio))
        return _img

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
    

class Inpainting(A_functions):
    def __init__(self, mask_type, mask_len_range=None, mask_prob_range=None, channels=3, resolution=256, sigma_noise=0.0, device='cuda'):
        """
        Box inpainting mask generator (center box).

        Args:
            mask_len_range: tuple(min_len, max_len) for side length of the box (inclusive)
            channels: number of channels (default: 3 for RGB)
            in_resolution: image size (assumed square)
            sigma_noise: noise sigma
            device: device to run on
        """
        super().__init__()
        self.channels = channels
        self.img_dim = resolution
        self.sigma_noise = sigma_noise
        # self.task = 'inpaint'
        
        margin = resolution // 8
        self.mask_gen = mask_generator(mask_type, mask_len_range, mask_prob_range, resolution, margin=(margin, margin))
        self.mask = self.mask_gen(torch.zeros(1, 3, resolution, resolution, device=self.device))
        self.mask = self.mask[0:1, 0:1, :, :]

        # # --- Handle Hydra ListConfig ---
        # if not isinstance(mask_len_range, (list, tuple)):
        #     mask_len_range = list(mask_len_range)  # Convert ListConfig → list

        # # Pick a random length in the given range
        # if isinstance(mask_len_range, (list, tuple)) and len(mask_len_range) == 2:
        #     box_len = torch.randint(int(mask_len_range[0]), int(mask_len_range[1]) + 1, (1,)).item()
        # else:
        #     box_len = int(mask_len_range[0])  # Single value case

        # # Compute centered box coordinates
        # cx, cy = self.img_dim // 2, self.img_dim // 2
        # half = box_len // 2
        # x1, y1 = cx - half, cy - half
        # x2, y2 = cx + half, cy + half

        # # Create mask (1 = keep, 0 = missing)
        # self.mask = torch.ones((self.img_dim, self.img_dim), dtype=torch.float32, device=device)
        # self.mask[y1:y2, x1:x2] = 0.0
        
        # Flatten and find missing pixel indices
        mask_flat = self.mask.reshape(-1)
        missing_r = torch.nonzero(mask_flat == 0).long().reshape(-1) * channels
        missing_g = missing_r + 1
        missing_b = missing_g + 1
        self.missing_indices = torch.cat([missing_r, missing_g, missing_b], dim=0)

        # Kept indices
        self.kept_indices = torch.tensor(
            [i for i in range(channels * self.img_dim**2) if i not in self.missing_indices],
            device=device
        ).long()

        # Singular values (all ones for inpainting mask)
        self._singulars = torch.ones(channels * self.img_dim**2 - self.missing_indices.shape[0], device=device)

    def V(self, vec):
        temp = vec.clone().reshape(vec.shape[0], -1)
        out = torch.zeros_like(temp)
        out[:, self.kept_indices] = temp[:, :self.kept_indices.shape[0]]
        out[:, self.missing_indices] = temp[:, self.kept_indices.shape[0]:]
        return out.reshape(vec.shape[0], -1, self.channels).permute(0, 2, 1).reshape(vec.shape[0], -1)

    def Vt(self, vec):
        temp = vec.clone().reshape(vec.shape[0], self.channels, -1).permute(0, 2, 1).reshape(vec.shape[0], -1)
        out = torch.zeros_like(temp)
        out[:, :self.kept_indices.shape[0]] = temp[:, self.kept_indices]
        out[:, self.kept_indices.shape[0]:] = temp[:, self.missing_indices]
        return out

    def U(self, vec):
        return vec.clone().reshape(vec.shape[0], -1)

    def Ut(self, vec):
        return vec.clone().reshape(vec.shape[0], -1)

    def singulars(self):
        return self._singulars

    def add_zeros(self, vec):
        temp = torch.zeros((vec.shape[0], self.channels * self.img_dim**2), device=vec.device)
        reshaped = vec.clone().reshape(vec.shape[0], -1)
        temp[:, :reshaped.shape[1]] = reshaped
        return temp

    def forward(self, x):
        return self.A(x)

    def hpy(self, x):
        return self.A_inv(x).reshape(x.shape[0], self.channels, self.img_dim, self.img_dim)
        
        
    def reverse(self, x):
        return x


def pdf(x, sigma=10):
    return torch.exp(torch.tensor([-0.5 * (x / sigma) ** 2]))

class UniDeblurring(A_functions):
    def mat_by_img(self, M, v):
        return torch.matmul(M, v.reshape(v.shape[0] * self.channels, self.img_dim, self.img_dim)).reshape(
            v.shape[0], self.channels, M.shape[0], self.img_dim
        )

    def img_by_mat(self, v, M):
        return torch.matmul(v.reshape(v.shape[0] * self.channels, self.img_dim, self.img_dim), M).reshape(
            v.shape[0], self.channels, self.img_dim, M.shape[1]
        )

    def __init__(self, kernel_size=25, img_dim=256, channels=3, sigma_noise = 0.0, device="cuda"):
        super().__init__()
        self.img_dim = img_dim
        self.channels = channels
        self.sigma_noise = sigma_noise
        self.device=device
        
        # kernel = torch.Tensor([pdf(-2, intensity), pdf(-1, intensity), pdf(0, intensity), 
        #                      pdf(1, intensity), pdf(2, intensity)]).to(device)
        # kernel = kernel / kernel.sum()
        kernel = torch.Tensor([1 / kernel_size] * kernel_size).to(device)
        
        # indices = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1)
        # kernel = torch.tensor([pdf(i, intensity) for i in indices]).to(device)
        # kernel = kernel / kernel.sum()
        # build 1D conv matrix
        H_small = torch.zeros(img_dim, img_dim, device=device)
        for i in range(img_dim):
            for j in range(i - kernel.shape[0] // 2, i + kernel.shape[0] // 2):
                if j < 0 or j >= img_dim:
                    continue
                H_small[i, j] = kernel[j - i + kernel.shape[0] // 2]
        # get the svd of the 1D conv
        self.U_small, self.singulars_small, self.V_small = torch.svd(H_small, some=False)
        ZERO = 3e-2
        self.singulars_small[self.singulars_small < ZERO] = 0
        # calculate the singular values of the big matrix
        self._singulars = torch.matmul(
            self.singulars_small.reshape(img_dim, 1), self.singulars_small.reshape(1, img_dim),
        ).reshape(img_dim ** 2)
        # sort the big matrix singulars and save the permutation
        self._singulars, self._perm = self._singulars.sort(descending=True)  # , stable=True)

    def V(self, vec):
        # invert the permutation
        temp = torch.zeros(vec.shape[0], self.img_dim ** 2, self.channels, device=vec.device)
        temp[:, self._perm, :] = vec.clone().reshape(vec.shape[0], self.img_dim ** 2, self.channels)
        temp = temp.permute(0, 2, 1)
        # multiply the image by V from the left and by V^T from the right
        out = self.mat_by_img(self.V_small, temp)
        out = self.img_by_mat(out, self.V_small.transpose(0, 1)).reshape(vec.shape[0], -1)
        return out

    def Vt(self, vec):
        # multiply the image by V^T from the left and by V from the right
        temp = self.mat_by_img(self.V_small.transpose(0, 1), vec.clone())
        temp = self.img_by_mat(temp, self.V_small).reshape(vec.shape[0], self.channels, -1)
        # permute the entries according to the singular values
        temp = temp[:, :, self._perm].permute(0, 2, 1)
        return temp.reshape(vec.shape[0], -1)

    def U(self, vec):
        # invert the permutation
        temp = torch.zeros(vec.shape[0], self.img_dim ** 2, self.channels, device=vec.device)
        temp[:, self._perm, :] = vec.clone().reshape(vec.shape[0], self.img_dim ** 2, self.channels)
        temp = temp.permute(0, 2, 1)
        # multiply the image by U from the left and by U^T from the right
        out = self.mat_by_img(self.U_small, temp)
        out = self.img_by_mat(out, self.U_small.transpose(0, 1)).reshape(vec.shape[0], -1)
        return out

    def Ut(self, vec):
        # multiply the image by U^T from the left and by U from the right
        temp = self.mat_by_img(self.U_small.transpose(0, 1), vec.clone())
        temp = self.img_by_mat(temp, self.U_small).reshape(vec.shape[0], self.channels, -1)
        # permute the entries according to the singular values
        temp = temp[:, :, self._perm].permute(0, 2, 1)
        return temp.reshape(vec.shape[0], -1)

    def singulars(self):
        return self._singulars.repeat(1, 3).reshape(-1)

    def add_zeros(self, vec):
        return vec.clone().reshape(vec.shape[0], -1)
    
    def forward(self, x):
        # x = postprocess(x)
        assert len(x.shape) == 4
        b, c, w, h = x.shape
        _img = self.A(x).reshape(b, c, w, h)
        return _img
    
    def reverse(self, x):
        assert len(x.shape) == 4
        # x = postprocess(x)
        b, c, w, h = x.shape
        _img = self.A_inv(x).reshape(b, c, w, h)
        return _img


def reflect_index(j, N):
    if j < 0:
        return -j - 1
    if j >= N:
        return (N - 1) - (j - N)
    return j

def pdf(x, sigma):
    return torch.exp(-0.5 * (x / sigma) ** 2)

