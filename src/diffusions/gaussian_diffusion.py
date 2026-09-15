from functools import partial
from typing import Tuple

import torch
from torch import nn
import numpy as np

from .loss_weighting import *


def make_beta_schedule(n_timestep, schedule, *args, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3, **kwargs):
    if schedule == "linear":
        betas = (
            np.linspace(linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=np.float64) ** 2
        )

    elif schedule == "cosine":
        timesteps = (
            np.arange(n_timestep + 1, dtype=np.float64) / n_timestep + cosine_s
        )
        alphas = timesteps / (1 + cosine_s) * np.pi / 2
        alphas = np.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = np.clip(betas, a_min=0, a_max=0.999)

    elif schedule == "sqrt_linear":
        betas = np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64)
    elif schedule == "sqrt":
        betas = np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64) ** 0.5
    else:
        raise ValueError(f"schedule '{schedule}' unknown.")
    return betas


def extract_into_tensor(a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int]) -> torch.Tensor:
    b, *_ = t.shape
    out = a.gather(-1, t)
    out = out.reshape(b, *((1,) * (len(x_shape) - 1)))
    return out


class Diffusion(nn.Module):

    def __init__(
        self,
        timesteps=1000,
        beta_schedule="linear",
        loss_type="l2",
        linear_start=1e-4,
        linear_end=2e-2,
        cosine_s=8e-3,
        parameterization="eps",
        noise_offset=False,
        smooth_reg=0.0,
        loss_weighting=None,
    ):
        super().__init__()
        self.num_timesteps = timesteps
        self.beta_schedule = beta_schedule
        self.linear_start = linear_start
        self.linear_end = linear_end
        self.cosine_s = cosine_s
        assert parameterization in ["eps", "x0", "v"], "currently only supporting 'eps' and 'x0' and 'v'"
        self.parameterization = parameterization
        self.loss_type = loss_type
        self.noise_offset = noise_offset
        self.smooth_reg = smooth_reg
        
        self.loss_weighting = loss_weighting
        
        betas = make_beta_schedule(timesteps, beta_schedule, linear_start=linear_start, linear_end=linear_end,
                                   cosine_s=cosine_s)
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = np.sqrt(1. - alphas_cumprod)
        sqrt_recip_alphas_cumprod = np.sqrt(1.0 / alphas_cumprod)
        sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / alphas_cumprod - 1)

        self.betas = betas
        self.register("mean_reg_variation", 0.0)
        self.register("alphas_cumprod", alphas_cumprod)
        self.register("sqrt_alphas_cumprod", sqrt_alphas_cumprod)
        self.register("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod)
        self.register("sqrt_recip_alphas_cumprod", sqrt_recip_alphas_cumprod)
        self.register("sqrt_recipm1_alphas_cumprod", sqrt_recipm1_alphas_cumprod)

        self.device = self.mean_reg_variation.device
    
    def register(self, name: str, value: np.ndarray) -> None:
        self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def _predict_xstart_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        return (
            extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    #TODO: optimize gpu utility
    def smooth_regularize(self, x0_pred, latent_noise, mean_reg_variation, t, decay=0.01):
        """
        Calculates the variation penalty and mean variation for a given predicted image and latent noise.
        As given by https://arxiv.org/pdf/2312.04410.pdf
        => https://github.com/SHI-Labs/Smooth-Diffusion/blob/main/train_smooth_diffusion.py#L306

        Args:
            x0_pred (torch.Tensor): The predicted image tensor.
            latent_noise (torch.Tensor): The latent noise tensor.
            mean_reg_variation (float): The mean regularization variation.
            sqrt_one_minus_alpha_prod (float): The square root of one minus the product of alphas.
            decay (float, optional): The decay factor. Defaults to 0.01.

        Returns:
            variation_penalty (torch.Tensor): The calculated variation penalty.
            variation_mean (torch.Tensor): The calculated mean variation.
            reg_variations (torch.Tensor): The calculated regularization variations.
        """
    

        noise = torch.randn_like(x0_pred) / torch.sqrt(torch.cumprod(torch.tensor(x0_pred.shape[1:]), 0))[-1]
        noise.requires_grad_(True)
        noise = noise * extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x0_pred.shape)
        grad, = torch.autograd.grad(
            outputs=(x0_pred * noise).sum(), inputs=latent_noise, create_graph=True
        )
        reg_variations = torch.sqrt(grad.pow(2).sum(3).sum(2).sum(1)).to(self.device)

        variation_mean = mean_reg_variation + torch.tensor(decay).to(self.device) * (reg_variations.mean() - mean_reg_variation)

        variation_penalty = (reg_variations - variation_mean.to(self.device)).pow(2).mean()

        return variation_penalty, variation_mean.detach(), reg_variations

    def q_sample(self, x_start, t, noise):
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def get_v(self, x, noise, t):
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x.shape) * noise -
            extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x.shape) * x
        )

    def get_loss(self, pred, target, mean=True):
        if self.loss_type == 'l1':
            loss = (target - pred).abs()
            if mean:
                loss = loss.mean()
        elif self.loss_type == 'l2':
            if mean:
                loss = torch.nn.functional.mse_loss(target, pred)
            else:
                loss = torch.nn.functional.mse_loss(target, pred, reduction='none')
        else:
            raise NotImplementedError("unknown loss type '{loss_type}'")

        return loss

    def p_losses(self, model, x_start, t, cond=None):
        noise = torch.randn_like(x_start)
            
        # Adding noise offset https://www.crosslabs.org//blog/diffusion-with-offset-noise
        if self.noise_offset:
            noise = noise + self.noise_offset * torch.randn(
                (x_start.shape[0], x_start.shape[1], 1, 1), device=self.device
            )    
        
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_output = model(x_start=x_start, x=x_noisy, t=t, cond=cond)
    
        if self.parameterization == "x0":
            target = x_start
            x0_pred = model_output
        elif self.parameterization == "eps":
            target = noise
            x0_pred = self._predict_xstart_from_eps(x_noisy, t, model_output)
        elif self.parameterization == "v":
            target = self.get_v(x_start, noise, t)
            raise NotImplementedError("please define the function to get x0_pred first")
        else:
            raise NotImplementedError("please select another parameterization from ['eps', 'x0', 'v']")


        loss_simple = self.get_loss(model_output, target, mean=False)
        
        
        #calculate loss weighting
        loss_weight = self.loss_weighting(t, self.alphas_cumprod)
        
        # calculate the smoothness regularization
        # reg_loss, mean_reg_variation, reg_variations = self.smooth_regularize(x0_pred, noise, self.mean_reg_variation, t)
        # smooth_loss = self.smooth_reg * reg_loss
        
        loss = loss_weight.view(-1,  *((1,) * (len(loss_simple.shape) - 1))) * loss_simple #+ smooth_loss

        return loss, x0_pred