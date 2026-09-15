import torch
import torch.nn as nn
from typing import Tuple, Set, List, Dict, Callable, Any, Optional
from abc import ABC, abstractmethod
from einops import rearrange
from generative.networks.nets import AutoencoderKL as AEKL
from accelerate import cpu_offload, cpu_offload_with_hook
from matplotlib import pyplot as plt
import gc

from src.utils import * 

from ..accelerator import AccelerateParent
from .segmentation.dim2.medformer import MedFormer
from .calid.cldm import *
from .beatgans.dmcvr_unet_autoenc import DMCVRAutoencModel
from .beatgans.bg_unet_autoenc import BeatGANsAutoencModel

from ..utils import instantiate_from_config, remove_module_prefix, vid_or_image_to_disk

# @torch.compile()
class BaseModel(ABC, nn.Module, AccelerateParent):
    def __init__(self) -> None:
        super(BaseModel, self).__init__()

    def load_pretrained(self, *args, **kwargs): 
        pass

    def lock_n_load(self, *args, **kwargs):
        pass

    def encode(self, *args, **kwargs):
        pass 

    def vae_encode(self, x, *args, **kwargs):
        return x

    def vae_decode(self,x, *args, **kwargs):
        return x

    def enable_cpu_offload(self, *args, **kwargs):
        pass

    def init_from_ckpt(self, path):
        sd = torch.load(path, map_location="cpu", mmap=True)["model"]
        try:
            msg = self.load_state_dict(sd, strict=True)
        except RuntimeError:
            # If strict loading fails, try removing the module prefix
            print("Strict loading failed. Attempting to remove module prefix...")
            new_sd = {k.replace('module.', ''): v for k, v in sd.items()}
            msg = self.load_state_dict(new_sd, strict=False)
    
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Loading pre-trained {self.__class__.__name__}")
        print("Missing keys:")
        print(msg.missing_keys)
        print("Unexpected keys:")
        print(msg.unexpected_keys)
        print(f"Restored from {path}")


class DiffAE(BaseModel):
    def __init__(self, unet_cfg, encoder_cfg, ckpt_path=None):
        super().__init__()
        self.bg_autoenc = BeatGANsAutoencModel(unet_cfg, encoder_cfg)

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path)

        self.lock_n_load()

    
    def linp(self, xt_1, xt_2, alpha, *args, **kwargs):
        return (1 - alpha) * xt_1 + alpha * xt_2

    def prepare_condition(self, x, *args, **kwargs):
        current = x['current']
        style = self.bg_autoenc.encode(current)
        cond = dict(
            style = style,
        )
        return cond

    @torch.no_grad()
    def sample(self, batch, sampler, interpolator, device, *args, steps=20, strength=1, noise=None, clip_denoised=True, **kwargs):
        x0, sbj = batch["sa"],  batch['sbj']
        cond = dict(
            current = x0,
        )
        gt_x0 = x0.clone()
        with torch.no_grad():
            # model handles if it goes to latent space as well as its conditioning
            x0 = self.vae_encode(x0)
            cond = self.prepare_condition(cond)
        # if noise is not given, encode stochastically
        xt = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x0), cond=cond, uncond=None, cfg_scale=1.0, 
                                              cond_fn=None, x=x0, clip_denoised=clip_denoised, strength=strength) if noise is None else dict(out=noise)
        xt = xt["out"]

        x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt), x_size=xt.shape[1:], 
                                      cond=cond, uncond=None, cfg_scale=1.0, cond_fn=None, x_T=xt, clip_denoised=clip_denoised, strength=strength
                                      )

        out = self.vae_decode(x0_pred["out"])
        return sbj, gt_x0, out, x0_pred
        

    @torch.no_grad()
    def interpolate(self, batch, sampler, interpolator, device, *args, steps=20, strength=1, clip_denoised=True, alpha=0.5, **kwargs):
        x0, prev, next, sbj = batch["sa"], batch["prev_slice"], batch['next_slice'], batch['sbj']
        gt_x0 = x0.clone()
        cond_prev = dict(current = prev)
        cond_next = dict(current = next)

        with torch.no_grad():
            # model handles if it goes to latent space as well as its conditioning
            x0 = self.vae_encode(x0)
            x_prev = self.vae_encode(prev)
            x_next = self.vae_encode(next)

            cond_prev = self.prepare_condition(cond_prev)
            cond_next = self.prepare_condition(cond_next)

        xt_prev = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x_prev), cond=cond_prev, uncond=None, cfg_scale=1.0, 
                                              cond_fn=None, x=x_prev, clip_denoised=clip_denoised, strength=strength)
        xt_next = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x_next), cond=cond_next, uncond=None, cfg_scale=1.0, 
                                              cond_fn=None, x=x_next, clip_denoised=clip_denoised, strength=strength)

        xt = interpolator(x0_1=x_prev, x0_2=x_next ,xt_1=xt_prev['out'], xt_2=xt_next['out'], alpha=alpha)



        cond = dict(
            style = self.linp(cond_prev['style'], cond_next['style'], alpha=alpha),
        )


        x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt), x_size=xt.shape[1:], 
                                      cond=cond, uncond=None, cfg_scale=1.0, cond_fn=None, x_T=xt, clip_denoised=clip_denoised, strength=strength
                                      )

        out = self.vae_decode(x0_pred['out'])

        return sbj, gt_x0, out, x0_pred


    @torch.no_grad()
    def upsample_original(self, sa, sampler, interpolator, device, *args, steps=20, strength=1, clip_denoised=True, alpha=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], **kwargs):
        b, c, s, h, w = sa.shape
        heart = []
        for i in range(s - 1):
            img1, img2 = sa[:, :, i, ...], sa[:, :, i + 1, ...]
            heart.append(sa[:, :, i, ...].unsqueeze(2))  # b,c,s,h,w

            cond_prev = dict(current=img1)
            cond_next = dict(current=img2)

            with torch.no_grad():
                # model handles if it goes to latent space as well as its conditioning
                x_prev = self.vae_encode(img1)
                x_next = self.vae_encode(img2)

                cond_prev = self.prepare_condition(cond_prev)
                cond_next = self.prepare_condition(cond_next)

            xt_prev = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x_prev), cond=cond_prev, uncond=None, cfg_scale=1.0,
                                                  cond_fn=None, x=x_prev, clip_denoised=True, strength=strength)
            xt_next = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x_next), cond=cond_next, uncond=None, cfg_scale=1.0,
                                                  cond_fn=None, x=x_next, clip_denoised=True, strength=strength)

            for a in alpha:
                xt = interpolator(x0_1=x_prev, x0_2=x_next, xt_1=xt_prev['out'], xt_2=xt_next['out'], alpha=a)

                cond = dict(
                    style=self.linp(cond_prev['style'], cond_next['style'], alpha=a),
                )

                x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt), x_size=xt.shape[1:],
                                              cond=cond, uncond=None, cfg_scale=1.0, cond_fn=None, x_T=xt, clip_denoised=True, strength=strength
                                              )

                x0_pred = self.vae_decode(x0_pred['out'])

                heart.append(x0_pred.unsqueeze(2))  # b,c,s,h,w
        heart.append(sa[:, :, -1, ...].unsqueeze(2))
        sa = torch.cat(heart, dim=2).clamp(-1, 1)
        return sa

    @torch.no_grad()
    def upsample(self, sa, sampler, interpolator, device, *args, scale=4, steps=20, strength=1, clip_denoised=True, alpha=0.5, **kwargs):
        for i in range(scale):
            b, c, s, h ,w = sa.shape
            heart = []
            for i in range(s - 1):
                img1, img2 = sa[:,:, i,...], sa[:,:, i+1, ...]
                heart.append(sa[:,:,i, ...].unsqueeze(2)) #b,c,s,h,w
                
                cond_prev = dict(current = img1)
                cond_next = dict(current = img2)

                with torch.no_grad():
                    # model handles if it goes to latent space as well as its conditioning
                    x_prev = self.vae_encode(img1)
                    x_next = self.vae_encode(img2)

                    cond_prev = self.prepare_condition(cond_prev)
                    cond_next = self.prepare_condition(cond_next)

                xt_prev = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x_prev), cond=cond_prev, uncond=None, cfg_scale=1.0, 
                                                    cond_fn=None, x=x_prev, clip_denoised=True, strength=strength)
                xt_next = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x_next), cond=cond_next, uncond=None, cfg_scale=1.0, 
                                                    cond_fn=None, x=x_next, clip_denoised=True, strength=strength)

                xt = interpolator(x0_1=x_prev, x0_2=x_next ,xt_1=xt_prev['out'], xt_2=xt_next['out'], alpha=alpha)

                cond = dict(
                    style = self.linp(cond_prev['style'], cond_next['style'], alpha=alpha),
                )


                x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt), x_size=xt.shape[1:], 
                                            cond=cond, uncond=None, cfg_scale=1.0, cond_fn=None, x_T=xt, clip_denoised=True, strength=strength
                                            )

                x0_pred = self.vae_decode(x0_pred['out'])

                heart.append(x0_pred.unsqueeze(2)) #b,c,s,h,w
            heart.append(sa[:,:,-1, ...].unsqueeze(2))
            sa = torch.cat(heart, dim=2).clamp(-1, 1)
        return sa


    def forward(self, x, t, y=None, cond=None, style=None, noise=None, t_cond=None, x_start=None, **kwargs):
        cond = cond['style']
        return self.bg_autoenc.forward(x_start, x, t, y, cond, style, noise, t_cond, **kwargs)
    

class DMCVR(BaseModel):
    def __init__(self, seg_model_path, medformer_cfg, unet_cfg, encoder_cfg, ckpt_path=None):
        super().__init__()
        self.segmodel = MedFormer(**medformer_cfg)
        self.bg_autoenc = DMCVRAutoencModel(unet_cfg, encoder_cfg)
        self.segmodel_path = seg_model_path

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path)

        self._load_medformer(seg_model_path)
        self.lock_n_load()

    @torch.no_grad()
    def _load_medformer(self, seg_model_path):
        state = torch.load(seg_model_path, map_location="cpu", mmap=True)["model"]
        self.segmodel.load_state_dict(remove_module_prefix(state), strict=True)
        self.segmodel.eval()
        for p in self.segmodel.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.bg_autoenc is not None:
            self.bg_autoenc.train(mode)

        if self.segmodel is not None:
            self.segmodel.eval()
            for p in self.segmodel.parameters():
                p.requires_grad = False
        return self

    @torch.no_grad()
    def lock_n_load(self):
        for p in self.segmodel.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def load_pretrained(self, *args, **kwargs) -> Set[str]:
        self._load_medformer()
        return None
    
    def linp(self, xt_1, xt_2, alpha, *args, **kwargs):
        return (1 - alpha) * xt_1 + alpha * xt_2

    def prepare_condition(self, x, *args, **kwargs):
        current = x['current']
        with torch.no_grad():
            seg_style = self.segmodel.encode(current)
        style = self.bg_autoenc.encode(current)
        cond = dict(
            seg_style = seg_style,
            style = style,
        )
        return cond

    @torch.no_grad()
    def sample(self, batch, sampler, interpolator, device, *args, steps=20, strength=1, noise=None, clip_denoised=True, **kwargs):
        x0, sbj = batch["sa"],  batch['sbj']
        cond = dict(
            current = x0,
        )
        gt_x0 = x0.clone()
        with torch.no_grad():
            # model handles if it goes to latent space as well as its conditioning
            x0 = self.vae_encode(x0)
            cond = self.prepare_condition(cond)
        # if noise is not given, encode stochastically
        xt = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x0), cond=cond, uncond=None, cfg_scale=1.0, 
                                              cond_fn=None, x=x0, clip_denoised=clip_denoised, strength=strength) if noise is None else dict(out=noise)
        xt = xt["out"]

        x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt), x_size=xt.shape[1:], 
                                      cond=cond, uncond=None, cfg_scale=1.0, cond_fn=None, x_T=xt, clip_denoised=clip_denoised, strength=strength
                                      )

        out = self.vae_decode(x0_pred["out"])

        return sbj, gt_x0, out, x0_pred

    @torch.no_grad()
    def interpolate(self, batch, sampler, interpolator, device, *args, steps=20, strength=1, clip_denoised=True, alpha=0.5, **kwargs):
        x0, prev, next, sbj = batch["sa"], batch["prev_slice"], batch['next_slice'], batch['sbj']
        gt_x0 = x0.clone()
        cond_prev = dict(current = prev)
        cond_next = dict(current = next)

        with torch.no_grad():
            # model handles if it goes to latent space as well as its conditioning
            x0 = self.vae_encode(x0)
            x_prev = self.vae_encode(prev)
            x_next = self.vae_encode(next)

            cond_prev = self.prepare_condition(cond_prev)
            cond_next = self.prepare_condition(cond_next)


        xt_prev = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x_prev), cond=cond_prev, uncond=None, cfg_scale=1.0, 
                                              cond_fn=None, x=x_prev, clip_denoised=clip_denoised, strength=strength)
        xt_next = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x_next), cond=cond_next, uncond=None, cfg_scale=1.0, 
                                              cond_fn=None, x=x_next, clip_denoised=clip_denoised, strength=strength)

        xt = interpolator(x0_1=x_prev, x0_2=x_next ,xt_1=xt_prev['out'], xt_2=xt_next['out'], alpha=alpha)


        cond = dict(
            seg_style = self.linp(cond_prev['seg_style'], cond_next['seg_style'], alpha=alpha),
            style = self.linp(cond_prev['style'], cond_next['style'], alpha=alpha),
        )


        x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt), x_size=xt.shape[1:], 
                                      cond=cond, uncond=None, cfg_scale=1.0, cond_fn=None, x_T=xt, clip_denoised=clip_denoised, strength=strength
                                      )

        out = self.vae_decode(x0_pred['out'])

        return sbj, gt_x0, out, x0_pred


    @torch.no_grad()
    def upsample(self, sa, sampler, interpolator, device, *args, scale=4, steps=20, strength=1, clip_denoised=True, alpha=0.5, **kwargs):
        for i in range(scale):
            b, c, s, h ,w = sa.shape
            heart = []
            for i in range(s - 1):
                img1, img2 = sa[:,:, i,...], sa[:,:, i+1, ...]
                heart.append(sa[:,:,i, ...].unsqueeze(2)) #b,c,s,h,w
                
                cond_prev = dict(current = img1)
                cond_next = dict(current = img2)

                with torch.no_grad():
                    # model handles if it goes to latent space as well as its conditioning
                    x_prev = self.vae_encode(img1)
                    x_next = self.vae_encode(img2)

                    cond_prev = self.prepare_condition(cond_prev)
                    cond_next = self.prepare_condition(cond_next)

                xt_prev = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x_prev), cond=cond_prev, uncond=None, cfg_scale=1.0, 
                                                    cond_fn=None, x=x_prev, clip_denoised=True, strength=strength)
                xt_next = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x_next), cond=cond_next, uncond=None, cfg_scale=1.0, 
                                                    cond_fn=None, x=x_next, clip_denoised=True, strength=strength)

                xt = interpolator(x0_1=x_prev, x0_2=x_next ,xt_1=xt_prev['out'], xt_2=xt_next['out'], alpha=alpha)

                cond = dict(
                    seg_style = self.linp(cond_prev['seg_style'], cond_next['seg_style'], alpha=alpha),
                    style = self.linp(cond_prev['style'], cond_next['style'], alpha=alpha),
                )


                x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt), x_size=xt.shape[1:], 
                                            cond=cond, uncond=None, cfg_scale=1.0, cond_fn=None, x_T=xt, clip_denoised=True, strength=strength
                                            )

                x0_pred = self.vae_decode(x0_pred['out'])

                heart.append(x0_pred.unsqueeze(2)) #b,c,s,h,w
            heart.append(sa[:,:,-1, ...].unsqueeze(2))
            sa = torch.cat(heart, dim=2).clamp(-1, 1)
        return sa


    def forward(self, x, t, y=None, cond=None, style=None, noise=None, t_cond=None, seg_style=None, x_start=None, **kwargs):
        seg_style = cond['seg_style']
        cond = cond['style']
        return self.bg_autoenc.forward(x_start, x, t, y, cond, style, noise, t_cond, seg_style, **kwargs)
    
class Calid(BaseModel):

    def __init__(
        self,
        medaekl_path: str,
        unet_cfg: Optional[Dict[str, Any]],
        vae_cfg: Optional[Dict[str, Any]],
        clip_cfg: Optional[Dict[str, Any]],
        controlnet_cfg: Optional[Dict[str, Any]],
        latent_scale_factor: float = 0.95,
        mode: float = "original",
        ckpt_path: Optional[str] = None
    ):
        
        super().__init__()
        self.medaekl_path = medaekl_path
        self.unet = ControlledUnetModel(**unet_cfg)
        self.vae = AEKL(**vae_cfg)
        self.clip = FrozenOpenCLIPEmbedder(**clip_cfg)
        self.mode = mode
        if unet_cfg.dims == 3:
            self.controlnet = ControlNet3D(**controlnet_cfg)
        else:
            if self.mode == "original":
                self.controlnet = ControlNet(**controlnet_cfg)
            elif self.mode == "VAE":
                self.controlnet = ControlNetVAE(**controlnet_cfg)
            else:
                raise ValueError(f"Mode {self.mode} not supported")
        self.scale_factor = latent_scale_factor
        self.control_scales = [1.0] * 13
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path)

        self._load_med_aekl()
        self.lock_n_load()

    @torch.no_grad()
    def _load_med_aekl(self):
        state = torch.load(self.medaekl_path, map_location="cpu", mmap=True)
        state = state["model"]
        try:
            self.vae.load_state_dict(state, strict=True)
        except Exception as e:
            new_state = {}
            new_state['model'] = {}
            
            for k, v in state.items():
                name = k[7:] # remove `module.`
                new_state['model'][name] = v
            self.vae.load_state_dict(new_state['model'])
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad = False

    def lock_n_load(self):
        locks = [self.vae, self.clip]
        for lock in locks:
            lock.eval()
            for p in lock.parameters():
                p.requires_grad = False
        
    def train(self, mode: bool = True):
        super().train(mode)
        if self.unet is not None:
            self.unet.train(mode)
        if self.controlnet is not None:
            self.controlnet.train(mode)

        if self.vae is not None:
            self.vae.eval()
            for p in self.vae.parameters():
                p.requires_grad = False
        if self.clip is not None:
            self.clip.eval()
            for p in self.clip.parameters():
                p.requires_grad = False
        return self


    @torch.no_grad()
    def load_pretrained(self, *args, **kwargs) -> Set[str]:
        self._load_med_aekl()
        return None
    
    def reconstruct(self, x):
        enc = self.vae_encode(x)
        dec = self.vae_decode(enc)
        return dec

    @torch.no_grad()
    def vae_encode(self, image: torch.Tensor, sample: bool=True) -> torch.Tensor:
        # return image
        temp = self.vae.encode_stage_2_inputs(image)
        return temp * self.scale_factor
        
    @torch.no_grad()
    def vae_decode(self, z: torch.Tensor) -> torch.Tensor:
        # return z
        return self.vae.decode_stage_2_outputs(z / self.scale_factor)

    def prepare_condition(self, x: torch.Tensor, *args, mode="original", **kwargs) -> Dict[str, torch.Tensor]:
        
        current, next, prev, text_embed = x['current'], x['next'], x['prev'], x['text_embed']
        
        is_string = all(isinstance(element, str) for element in text_embed)
        if mode == "VAE":
            return dict(
                c_txt=self.clip.encode(text_embed) if is_string else text_embed.float().view(-1,1),
                c_img=torch.cat([self.vae_encode(prev), self.vae_encode(next)], dim=1)
            )
        elif mode == "original":
            return dict(
                c_txt=self.clip.encode(text_embed) if is_string else text_embed.float().view(-1, 1),
                c_img=torch.cat([prev, next], dim=1)
            )
        
    def encode(self, x):
        return None

    @torch.no_grad()
    def sample(self, batch, sampler, interpolator, device, *args, steps=20, strength=1, noise=None, clip_denoised=False, **kwargs):
        x0, slice_cond, text_embed, sbj = batch["sa"], batch["slice_cond"], batch['text_embed'], batch['sbj']
        prev, next = slice_cond[:,:,0,...], slice_cond[:,:,1,...]
        cond = dict(
            current = x0,
            prev = prev,
            next = next,
            text_embed = text_embed,
        )
        gt_x0 = x0.clone()
        with torch.no_grad():
            # model handles if it goes to latent space as well as its conditioning
            x0 = self.vae_encode(x0)
            cond = self.prepare_condition(cond, [""]*x0.shape[0], mode=self.mode)
        # if noise is not given, encode stochastically
        xt = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x0), cond=cond, uncond=None, cfg_scale=1.0, 
                                              cond_fn=None, x=x0, clip_denoised=clip_denoised, strength=strength) if noise is None else dict(out=noise)
        xt = xt["out"]

        x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt), x_size=xt.shape[1:], 
                                      cond=cond, uncond=None, cfg_scale=1.0, cond_fn=None, x_T=xt, clip_denoised=clip_denoised, strength=strength
                                      )

        out = self.vae_decode(x0_pred['out'])

        return sbj, gt_x0, out, x0_pred

    @torch.no_grad()
    def interpolate(self, batch, sampler, interpolator, device, *args, steps=20, strength=1, noise=None, clip_denoised=False, alpha=0.5, **kwargs):
        x0, slice_cond, text_embed, sbj = batch["sa"], batch["slice_cond"], batch['text_embed'], batch['sbj']
        prev, next = slice_cond[:,:,0,...], slice_cond[:,:,1,...]        
        gt_x0 = x0.clone()
        cond_prev = dict(current = x0, prev = prev, next = prev, text_embed=text_embed)
        cond_next = dict(current = x0, prev = next, next = next, text_embed=text_embed)
        cond_current = dict(current =x0, prev= prev, next=next, text_embed=text_embed)

        with torch.no_grad():
            # model handles if it goes to latent space as well as its conditioning
            x0 = self.vae_encode(x0)
            x_prev = self.vae_encode(prev)
            x_next = self.vae_encode(next)

            cond_prev = self.prepare_condition(cond_prev, [""]*x0.shape[0], mode=self.mode)
            cond_next = self.prepare_condition(cond_next, [""]*x0.shape[0], mode=self.mode)
            cond_current = self.prepare_condition(cond_current, [""]*x0.shape[0], mode=self.mode)


        if noise is None:
            xt_prev = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x0), cond=cond_prev, uncond=None, cfg_scale=1.0, 
                                                cond_fn=None, x=x_prev, clip_denoised=clip_denoised, strength=strength)
            xt_next = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(x0), cond=cond_next, uncond=None, cfg_scale=1.0, 
                                                cond_fn=None, x=x_next, clip_denoised=clip_denoised, strength=strength)

            xt = interpolator(x0_1=x_prev, x0_2=x_next ,xt_1=xt_prev['out'], xt_2=xt_next['out'], alpha=alpha)
        else: 
            xt = noise


        x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt), x_size=xt.shape[1:], 
                                      cond=cond_current, uncond=None, cfg_scale=1.0, cond_fn=None, x_T=xt, clip_denoised=clip_denoised, strength=strength
                                      )

        out = self.vae_decode(x0_pred['out'])

        return sbj, gt_x0, out, x0_pred
    @torch.no_grad()
    def upsample(self, sa, sampler, interpolator, device, *args, scale=4, steps=20, strength=1, clip_denoised=False, alpha=0.5, **kwargs):
        for i in range(scale):
            b, c, s, *_ = sa.shape
            heart = []
            for i in range(s - 1):
                img1, img2 = sa[:,:, i,...], sa[:,:, i+1, ...]
                heart.append(sa[:,:,i, ...].unsqueeze(2)) #b,c,s,h,w
                

                cond_prev = dict(current = None, prev = img1, next = img1, text_embed = [""]*img1.shape[0])
                cond_next = dict(current = None, prev = img2, next = img2, text_embed = [""]*img1.shape[0])
                cond_current = dict(current =None, prev= img1, next=img2, text_embed = [""]*img1.shape[0])
                
                with torch.no_grad():
                    # model handles if it goes to latent space as well as its conditioning
                    x_prev = self.vae_encode(img1)
                    x_next = self.vae_encode(img2)

                    cond_prev = self.prepare_condition(cond_prev, mode=self.mode)
                    cond_next = self.prepare_condition(cond_next, mode=self.mode)
                    cond_current = self.prepare_condition(cond_current, mode=self.mode)

                self.control_scales = [1.0] * 13
                xt_prev = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(img1), cond=cond_prev, uncond=None, cfg_scale=1.0, 
                                                        cond_fn=None, x=x_prev, clip_denoised=clip_denoised, strength=strength)
                xt_next = sampler.ddim_reverse_sample(self, device, steps=steps, batch_size=len(img1), cond=cond_next, uncond=None, cfg_scale=1.0, 
                                                        cond_fn=None, x=x_next, clip_denoised=clip_denoised, strength=strength)


                xt = interpolator(x0_1=x_prev, x0_2=x_next ,xt_1=xt_prev['out'], xt_2=xt_next['out'], alpha=alpha)

                self.control_scales = [1.0] * 13

                x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt), x_size=xt.shape[1:], 
                                                cond=cond_current, uncond=None, cfg_scale=1.0, cond_fn=None, x_T=xt, clip_denoised=clip_denoised, strength=strength
                                                )


                x0_pred = self.vae_decode(x0_pred["out"])
                heart.append(x0_pred.unsqueeze(2)) #b,c,s,h,w
            heart.append(sa[:,:,-1, ...].unsqueeze(2))
            sa = torch.cat(heart, dim=2).clamp(-1, 1)
        return sa

    def forward(self, x, t, *args, cond=None, **kwargs ):
        c_txt = cond["c_txt"]
        c_img = cond["c_img"]
        control = self.controlnet(
            x=x, hint=c_img,
            timesteps=t, context=c_txt,
        )
        control = [c * scale for c, scale in zip(control, self.control_scales)]
        eps = self.unet(
            x=x, timesteps=t,
            context=c_txt, control=control, only_mid_control=False
        )
        return eps

class Bilinear(BaseModel):
    def __init__(self,
                 vae_cfg: Optional[Dict[str, Any]] = None,
                 medaekl_path: Optional[str] = None,
                 latent_scale_factor: float = 1.0):
        super().__init__()
        if vae_cfg is not None:
            self.vae = AEKL(**vae_cfg)
        else:
            self.vae = None
        self.latent_scale_factor = latent_scale_factor
        self.medaekl_path = medaekl_path
        if medaekl_path is not None:
            self._load_med_aekl()

    @torch.no_grad()
    def _load_med_aekl(self):
        state = torch.load(self.medaekl_path, map_location="cpu", mmap=True)
        state = state["model"]
        try:
            self.vae.load_state_dict(state, strict=True)
        except Exception as e:
            new_state = {}
            new_state['model'] = {}
            
            for k, v in state.items():
                name = k[7:] # remove `module.`
                new_state['model'][name] = v
            self.vae.load_state_dict(new_state['model'])
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad = False

    def lock_n_load(self):
        return
        
    @torch.no_grad()
    def load_pretrained(self, *args, **kwargs) -> Set[str]:
        return 
    
    def reconstruct(self, *args, **kwargs):
        return
    
    def vae_encode(self, image: torch.Tensor, sample: bool=True) -> torch.Tensor:
        if self.vae is not None:
            return self.vae.encode_stage_2_inputs(image) * self.latent_scale_factor
        else:
            return image
        
    def vae_decode(self, z: torch.Tensor) -> torch.Tensor:
        if self.vae is not None:
            return self.vae.decode_stage_2_outputs(z / self.latent_scale_factor)
        else:
            return z

    def prepare_condition(self, x: torch.Tensor, *args, mode="original", **kwargs) -> Dict[str, torch.Tensor]:
        return
        
    def encode(self, x):
        return None

    def sample(self, batch, sampler, interpolator, device, *args, steps=20, strength=1, noise=None, clip_denoised=True, **kwargs):
        return

    def interpolate(self, batch, sampler, interpolator, device, *args, steps=20, strength=1, clip_denoised=True, alpha=0.5, **kwargs):
        x0, slice_cond, text_embed, sbj = batch["sa"], batch["slice_cond"], batch['text_embed'], batch['sbj']
        
        gt_x0 = x0.clone()
        prev, next = slice_cond[:,:,0,...], slice_cond[:,:,1,...]
        if self.vae is not None:
            prev = self.vae_encode(prev)
            next = self.vae_encode(next)
            out = interpolator(x0_1=prev, x0_2=next, xt_1=prev, xt_2=next, alpha=alpha)
            out = self.vae_decode(out)
        else:
            out = interpolator(x0_1=prev, x0_2=next, xt_1=prev, xt_2=next, alpha=alpha)

        x0_pred = None
        return sbj, gt_x0, out, x0_pred
    @torch.no_grad()
    def upsample(self, sa, sampler, interpolator, device, *args, scale=4, steps=20, strength=1, clip_denoised=True, alpha=0.5, **kwargs):
        for i in range(scale):
            b, c, s, h ,w = sa.shape
            heart = []
            for i in range(s - 1):
                img1, img2 = sa[:,:, i,...], sa[:,:, i+1, ...]
                heart.append(sa[:,:,i, ...].unsqueeze(2)) #b,c,s,h,w
                
                x0_pred = (img1 + img2) / 2
                heart.append(x0_pred.unsqueeze(2)) #b,c,s,h,w
            heart.append(sa[:,:,-1, ...].unsqueeze(2))
            sa = torch.cat(heart, dim=2).clamp(-1, 1)
        return sa

    def forward(self, x, labels=None):
        return

class AEKLWrapper(BaseModel):
    def __init__(self, model_config):
        super().__init__()
        self.aekl = instantiate_from_config(model_config)

        # Check if ckpt_path exists in model_config and is not None
        if hasattr(model_config, 'ckpt_path') and model_config.ckpt_path is not None:
            self.init_from_ckpt(model_config.ckpt_path)
        
        self.latent_scale_factor = model_config.latent_scale_factor

    def init_from_ckpt(self, path):
        sd = torch.load(path, map_location="cpu", mmap=True)["model"]
        msg = self.aekl.load_state_dict(sd, strict=False)
        print("Loading pre-trained KL-VAE")
        print("Missing keys:")
        print(msg.missing_keys)
        print("Unexpected keys:")
        print(msg.unexpected_keys)
        print(f"Restored from {path}")


    def lock_n_load(self, *args, **kwargs):
        locks = [self.aekl]
        for lock in locks:
            lock.eval()
            for p in lock.parameters():
                p.requires_grad = False

    def prepare_condition(self, *args, **kwargs) -> Dict[str, torch.Tensor]:
        #TODO
        return

    def encode(self, x):
        return self.aekl.encode_stage_2_inputs(x) * self.latent_scale_factor

    def decode(self, x):
        return self.aekl.decode_stage_2_outputs(x / self.latent_scale_factor)

    def forward(self, *args, **kwargs):
        self.aekl(*args, **kwargs)
