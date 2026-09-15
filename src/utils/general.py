import os
import random
from collections import deque
import torch
import numpy as np
import nibabel as nib
import torch
import torchvision
import lpips
import wandb 
from matplotlib import pyplot as plt
from einops import rearrange
import re
import importlib
from PIL import Image

def remove_module_prefix(state_dict):
    return {k.replace('module.', ''): v for k, v in state_dict.items()}

def instantiate_from_config(config, *args, **kwargs):
    if not "target" in config:
        if config == '__is_first_stage__':
            return None
        elif config == "__is_unconditional__":
            return None
        raise KeyError("Expected key `target` to instantiate.")
    cls = get_obj_from_str(config["target"])
    return cls(*args, **config.get("params", dict()), **kwargs)

def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)

def estimate_model_size(model) -> float:
    """
    Estimate the size of a PyTorch model in gigabytes.

    Args:
    model (Union[torch.nn.Module, dict]): The PyTorch model or state_dict to estimate.

    Returns:
    float: Estimated size of the model in gigabytes.
    """
    if isinstance(model, torch.nn.Module):
        state_dict = model.state_dict()
    elif isinstance(model, dict):
        state_dict = model
    else:
        raise ValueError("Input must be a PyTorch model or state_dict")

    param_size = 0
    for param in state_dict.values():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024**2
    size_all_gb = size_all_mb / 1024

    return size_all_gb

class Meter:
    def __init__(self):
        self._deque = deque()
        self._count = 0
        self._total = 0.0

    def update(self, value):
        self._deque.append(value)
        self._count += 1
        self._total += value

    def reset(self):
        self._deque.clear()
        self._count = 0
        self._total = 0.0

    @property
    def avg(self):
        d = np.array(list(self._deque))
        return d.mean()

    @property
    def latest(self):
        return self._deque[-1] if len(self._deque) > 0 else None



def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def training_reproducibility_cudnn():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def _extend_vid_or_img(vid_img):
    if len(vid_img.shape) == 3:
        vid_img = vid_img.unsqueeze(-3)
    if len(vid_img.shape) == 4:
        vid_img = vid_img.unsqueeze(-3)
    if len(vid_img.shape) == 5:
        if vid_img.shape[1] == 1:
            vid_img = vid_img.repeat(1, 3, 1, 1, 1)
    else: 
        raise Exception("given shape of data cannot be handled")
    return vid_img

def prepare_for_tracker(vid_img, normalize=False):
    if normalize:
        vid_img = (vid_img + 1) / 2

    vid_img = _extend_vid_or_img(vid_img)
    if vid_img.shape[1] == 1:
        vid_img = torch.repeat_interleave(vid_img, 3, dim=1)
    elif vid_img.shape[1] == 3:
        vid_img = vid_img
    else:
        NotImplementedError("only 1 and 3 channel videos are supported")
    vid_img = rearrange(vid_img, 'b c t h w -> t c h (b w)').clamp(0,1).cpu().detach().numpy()
    vid_img = vid_img *255
    return vid_img

def videos_to_disk(path, vid):
    vid = rearrange(vid, 'b c t h w -> t (b h) w c').clamp(0,1).cpu().detach().numpy()
    vid = vid * 255    
    videos = [Image.fromarray(image) for image in vid.astype(np.uint8)]
    videos[0].save(path, save_all=True, append_images=videos[1:], duration=1000/8, loop=0)


def vid_or_image_to_disk(path, vid_img: torch.Tensor, normalize=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if normalize:
        vid_img = (vid_img + 1) / 2

    vid_img = _extend_vid_or_img(vid_img)
    videos_to_disk(path, vid_img)


def vid_or_image_to_nifti(path, vid_img: torch.Tensor, normalize=False):
    if not path.endswith('.nii.gz'):
        path = os.path.splitext(path)[0] + '.nii.gz'

    vid_img = vid_img[0,0,...]
    if normalize:
        vid_img = (vid_img + 1) / 2

    vid_img = vid_img.float().clamp(0,1).cpu().detach().numpy()
    img = nib.Nifti1Image(vid_img, np.eye(4))
    nib.save(img, path)

def delay2str(t):
    """
    Convert a given time in seconds to a formatted string representation with days, hours, minutes, and seconds.
    
    Parameters:
        t (int): The time in seconds to be converted.
    
    Returns:
        str: The formatted string representation of the time including days, hours, minutes, and seconds.
    """
    t = int(t)
    secs = t%60
    mins = (t//60)%60
    hours = (t//3600)%24
    days = t//86400
    string = f"{secs}s"
    if mins:
        string = f"{mins}m {string}"
    if hours:
        string = f"{hours}h {string}"
    if days:
        string = f"{days}d {string}"
    return string



def get_torchvision_unnormalize(mean, std):
    """
    Get unnormalize function. reference: https://github.com/pytorch/vision/issues/528

    Args:
        mean, std (list): Normalization parameters (RGB)

    Returns:
        unnormalize (torchvision.transforms.Normalize): Unnormalize function.
    """
    assert len(mean) == 3
    assert len(std) == 3
    mean = torch.tensor(mean, dtype=torch.float32)
    std = torch.tensor(std, dtype=torch.float32)

    unnormalize = torchvision.transforms.Normalize((-mean / std).tolist(), (1.0 / std).tolist())
    return unnormalize


def extract_seven_concurrent_numbers(text):
    pattern = r'\b\d{7}\b'
    seven_numbers = re.findall(pattern, text)
    return seven_numbers

def get_plane_from_normal_and_position(volume, normal_vectors=None, position_vectors=None, device=torch.device("cpu")):
    assert len(volume.shape) == 4, "Volume has to have 4 dimensions including batch dimension"
    b, h, w, s = volume.shape
    if normal_vectors is None:
        normal_vectors = torch.rand((b, 3), device=device) *2 - 1 #[-1, 1]
        normal_vectors = normal_vectors / torch.norm(normal_vectors, dim=1, keepdim=True)

    if position_vectors is None:
        position_vectors = torch.tensor([[h//2, w//2, s//2],]).repeat(b, 1).to(device)

    # Create a zero-centered grid for the new plane
    u = torch.linspace(-h//2, h//2, h)
    v = torch.linspace(-w//2, w//2, w)
    U, V = torch.meshgrid(u, v, indexing='ij')
    U = U.to(device)
    V = V.to(device)

    # Calculate basis vectors for the planes
    u_axes = torch.zeros_like(normal_vectors)
    v_axes = torch.zeros_like(normal_vectors)

    for i in range(b):
        if torch.allclose(normal_vectors[i], torch.tensor([0.0, 0.0, 1.0], device=device)) or torch.allclose(normal_vectors[i], torch.tensor([0.0, 0.0, -1.0], device=device)):
            u_axes[i] = torch.tensor([1.0, 0.0, 0.0])
            v_axes[i] = torch.tensor([0.0, 1.0, 0.0])
        else:
            u_axes[i] = torch.linalg.cross(normal_vectors[i], torch.tensor([0.0, 0.0, 1.0], device=device))
            u_axes[i] = u_axes[i] / torch.norm(u_axes[i])
            v_axes[i] = torch.linalg.cross(normal_vectors[i], u_axes[i])

    # Generate points on the planes, shifted by the position vectors
    X = position_vectors[:, 0, None, None] + U * u_axes[:, 0, None, None] + V * v_axes[:, 0, None, None]
    Y = position_vectors[:, 1, None, None] + U * u_axes[:, 1, None, None] + V * v_axes[:, 1, None, None]
    Z = position_vectors[:, 2, None, None] + U * u_axes[:, 2, None, None] + V * v_axes[:, 2, None, None]

    # Prepare points for interpolation
    points = torch.stack((X, Y, Z), dim=-1)

    for point in points:
        # Normalize grid coordinates to [-1, 1]
        point[:, :, 0] = (point[:, :, 0] - h/2) / (h/2)
        point[:, :, 1] = (point[:, :, 1] - w/2) / (w/2)
        point[:, :, 2] = (point[:, :, 2] - s/2) / (s/2)

    # Reshape grid for grid_sample
    points = points.unsqueeze(1)  # Add channel dimension

    # Reshape volume for grid_sample
    volume = volume.unsqueeze(1)  # Add channel dimension

    # Interpolate values
    plane_values = torch.nn.functional.grid_sample(
        volume.to(device),
        points.to(device),
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True
    ).squeeze(1).squeeze(1)  # Remove channel dimension
    return plane_values, normal_vectors, position_vectors