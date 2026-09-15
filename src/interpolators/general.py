import torch 
from abc import ABC, abstractmethod
import math

class BaseInterpolator(ABC, torch.nn.Module):
    """
    Defines the abstract class for all the loss weighting classes.
    """
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self):
        pass

class LinearInterpolator(BaseInterpolator):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, xt_1, xt_2, alpha, *args, **kwargs):
        """
        Compute the interpolated values between `xt_1` and `xt_2` using spherical linear interpolation.

        Parameters:
            xt_1 (torch.Tensor): The starting tensor values.
            xt_2 (torch.Tensor): The ending tensor values.
            alpha (float): The interpolation factor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            torch.Tensor: The interpolated tensor values.
        """
        return (1 - alpha) * xt_1 + alpha * xt_2


class SphericalLinearInterpolator(BaseInterpolator):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, xt_1, xt_2, alpha, *args, **kwargs):
        """
        Compute the interpolated values between `xt_1` and `xt_2` using spherical linear interpolation.

        Parameters:
            xt_1 (torch.Tensor): The starting tensor values.
            xt_2 (torch.Tensor): The ending tensor values.
            alpha (float): The interpolation factor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            torch.Tensor: The interpolated tensor values.
        """
        def cos(a, b):
            a = a.contiguous().view(-1)
            b = b.contiguous().view(-1)
            a = torch.nn.functional.normalize(a, dim=0)
            b = torch.nn.functional.normalize(b, dim=0)
            return (a * b).sum()
        theta = torch.arccos(cos(xt_1, xt_2))
        xt = (
            torch.sin((1 - alpha) * theta) * xt_1.flatten() + torch.sin(alpha * theta) * xt_2.flatten()
        ) / torch.sin(theta)
        xt = xt.view(-1, *xt_1.shape[1:])
        return xt

class NoiseDiffusionInterpolator(BaseInterpolator):
    def __init__(self,
                  mu=None,
                  nu=None,
                  delta=None,
                  beta=None,
                  clip=None,
                  gamma=0,
                  *args,
                  **kwargs
                  ):
        """
        https://arxiv.org/pdf/2403.08840
        """
        super().__init__()
        self.mu = mu
        self.nu = nu
        self.delta = delta
        self.beta = beta
        self.clip = clip
        self.gamma = gamma

    def forward(self, x0_1, x0_2,  xt_1, xt_2, alpha, *args, **kwargs):
        """
        https://arxiv.org/pdf/2403.08840.pdf noisediffusion style interpolation to make things more general 

        Default is slerp as defined:
        SLERP: https://en.wikipedia.org/wiki/Spherical_linear_interpolation 
        => mu = alpha = sin((1-lambda) * pi/2) , nu = beta = sin(lambda * pi/2)
        
        we switch notion of alpha to delta and lambda to alpha, to stay consistent with alpha being the interpolation factor
        """
        print(x0_1.shape, x0_2.shape, xt_1.shape, xt_2.shape)
        assert x0_1.shape == x0_2.shape == xt_1.shape == xt_2.shape, "shapes dont match"

        # define cases for usual slerp
        if self.delta is None and self.beta is None and self.mu is None and self.nu is None:
            self.mu, self.delta = torch.sin((torch.tensor(1 - alpha)) * torch.tensor(math.pi/2)), torch.sin((torch.tensor(1 - alpha)) * torch.tensor(math.pi/2))
            self.nu, self.beta = torch.sin(torch.tensor(alpha * math.pi/2)), torch.sin(torch.tensor(alpha * math.pi/2))

        if self.clip is not None:
            xt_1, xt_2 = xt_1.clip(-self.clip, self.clip), xt_2.clip(-self.clip, self.clip)
        
        inter = self.delta * xt_1 + self.beta * xt_2 + (self.mu - self.delta) * x0_1 + (self.nu  - self.beta) * x0_2 + self.gamma * torch.randn_like(xt_1)
        if self.clip is not None:
            inter = inter.clip(-self.clip, self.clip)

        return inter