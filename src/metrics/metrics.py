import torch
import torch.nn.functional as F
from torch.autograd import Variable
import lpips
from math import exp
from monai.losses import DiceLoss
from monai.metrics import HausdorffDistanceMetric as HausdorffDistance
from monai.metrics import SurfaceDistanceMetric as SurfaceDistance
from monai.networks.utils import one_hot
from src.accelerator import AccelerateParent

import lpips
import torch
import traceback
from ..utils import instantiate_from_config

class CompositeMetrics():
    """
    composite_metrics = CompositeMetrics()

    # For image metrics
    results_image = composite_metrics(cfg, gt=gt_images, pred=pred_images, mask=mask)

    # For generational metrics
    results_gen = composite_metrics(cfg, fake_path=fake_data_path)

    # For both
    results_all = composite_metrics(cfg, gt=gt_images, pred=pred_images, mask=mask, fake_path=fake_data_path)
    """
    def __call__(self, cfg, gt=None, pred=None, mask=None, fake_path=None, one_hot_enc=True, num_classes=4, apply_model=False):
        tasks = self._get_evaluation_tasks(cfg)

        if len(tasks) == 0:
            print("No metrics to evaluate", mode="warning")
            return None

        results = {}
        for task in tasks:
            task_name = task.name
            if isinstance(task, GenerationMetric):
                if fake_path is not None:
                    results.update(task(fake_path))
                else:
                    pass
            elif isinstance(task, (LPIPSMetric, MSEMetric, MAEMetric, SSIMMetric, PSNRMetric)):
                if gt is not None and pred is not None:
                    results[task_name] = task(gt, pred, mask).mean()
                else:
                    pass
            elif isinstance(task, (DiceMetric, HausdorffMetric, SurfaceDistanceMetric, SymmetricSurfaceDistanceMetric)):
                if gt is not None and pred is not None:
                    results.update(task(gt, pred, one_hot_enc, num_classes, apply_model))
            else:
                print(f"Unknown metric type: {task_name}")

        return results

    @staticmethod
    def _get_evaluation_tasks(cfg):
        tasks = []
        try: 
            for t in cfg:
                task_cls = instantiate_from_config(t)
                tasks.append(task_cls)
        except Exception as e : 
            print(f"Error loading tasks: {e}")
            print(traceback.format_exc())
        return tasks

class GenerationMetric:
    def __init__(self, gen_cfg):
        self.name = f"GenerationMetric"
        self.gen_cfg=gen_cfg

    def __call__(self, fake_path):
        import torch_fidelity  # optional dependency, only needed for generation metrics
        return torch_fidelity.calculate_metrics(
            input1=fake_path,
            **self.gen_cfg
        )

class SegmentationMetric(AccelerateParent):
    def __init__(self, seg_model_cfg=None):
        self.seg_model = instantiate_from_config(seg_model_cfg).to(self.device) if seg_model_cfg else None

    def preprocess(self, gt, pred, one_hot_enc=True, num_classes=4, apply_model=True):
        if apply_model and self.seg_model:
            pred = self.seg_model(pred)
        if one_hot_enc:
            gt = one_hot(gt, num_classes=num_classes)
            pred = one_hot(pred, num_classes=num_classes)
        return gt, pred

    def __call__(self, gt, pred, one_hot_enc=True, num_classes=None, apply_model=True):
        gt, pred = self.preprocess(gt, pred, one_hot_enc, num_classes, apply_model)
        metric = self.compute_metric(gt, pred)
        result = {}
        for i in range(metric.shape[1]):
            result[f"{self.name}_{i}"] = metric[:, i].mean()   #mean only to get rid of dimensions
        result[f"{self.name}_mean"] = metric.mean()
        return result

    def compute_metric(self, gt, pred):
        raise NotImplementedError("Subclasses must implement this method")


class DiceMetric(SegmentationMetric):
    def __init__(self, seg_model_cfg=None, *args, **kwargs):
        super().__init__(seg_model_cfg)
        self.name = "Dice"
        self.dice = DiceLoss(*args, **kwargs)
    
    def compute_metric(self, gt, pred):
        loss = self.dice(gt, pred)
        metric = 1 - loss
        return metric


class HausdorffMetric(SegmentationMetric):
    def __init__(self, seg_model_cfg=None, *args, **kwargs):
        super().__init__(seg_model_cfg)
        self.name = "Hausdorff"
        self.hd = HausdorffDistance(*args, **kwargs)
    
    def compute_metric(self, gt, pred):
        return self.hd(gt, pred)
    
class SurfaceDistanceMetric(SegmentationMetric):
    def __init__(self, seg_model_cfg=None, *args, **kwargs):
        super().__init__(seg_model_cfg)
        self.name = "SurfaceDistance"
        self.sd = SurfaceDistance(*args, **kwargs)
    
    def compute_metric(self, gt, pred):
        return self.sd(gt, pred)

class SymmetricSurfaceDistanceMetric(SegmentationMetric):
    def __init__(self, seg_model_cfg=None, *args, **kwargs):
        super().__init__(seg_model_cfg)
        self.name = "SymmetricSurfaceDistance"
        self.sd = SurfaceDistance(*args, symmetric=True, **kwargs)
    
    def compute_metric(self, gt, pred):
        return self.sd(gt, pred)

class LPIPSMetric:
    def __init__(self, net='alex'):
        self.name = f"LPIPS_{net}"
        self.loss_fn = lpips.LPIPS(net=net)

    def __call__(self, img1, img2, mask=None):
        assert img1.shape == img2.shape, f"Shape mismatch: {img1.shape} vs {img2.shape}"
        if mask is not None:
            assert mask.shape == img1.shape, f"Invalid mask shape: {mask.shape} {img1.shape}"
        
        #LPIPS takes images as input with range [-1,1]
        img1 = img1 * 2 - 1
        img2 = img2 * 2 - 1

        self.loss_fn = self.loss_fn.to(img1.device)

        if len(img1.shape) == 5:
            return self._compute_3d_lpips(img1, img2, mask)
        else:
            return self.loss_fn(img1, img2)

    def _compute_3d_lpips(self, img1, img2, mask):
        lpips_list = []
        for i in range(img1.shape[2]):
            if mask is not None:
                non_zero_mask = (mask.sum(dim=(0, 1, 3, 4)) > 0)
                if not non_zero_mask[i]:
                    continue

            lpips_list.append(self.loss_fn(img1[:, :, i, :, :], img2[:, :, i, :, :]))
        
        return torch.stack(lpips_list).mean() if lpips_list else torch.tensor(0.0, device=img1.device)

class MSEMetric:
    def __init__(self, eps=1e-8):
        self.name = "MSE"
        self.eps = eps

    def __call__(self, img1, img2, mask=None):
        assert img1.shape == img2.shape, f"Shape mismatch: {img1.shape} vs {img2.shape}"
        if mask is not None:
            assert mask.shape == img1.shape, f"Invalid mask shape: {mask.shape} {img1.shape}"
        
        n, *_ = img1.shape
        img1 = img1.reshape(n, -1)
        img2 = img2.reshape(n, -1)
        if mask is not None:
            mask = mask.reshape(n, -1)

        squared_diff = (img1 - img2)**2

        if mask is not None:
            mask = (mask > 0).float()
            mse_values = (squared_diff * mask).sum(dim=[-1]) / (mask.sum(dim=[-1]) + self.eps)
        else:
            mse_values = squared_diff.mean(dim=[-1])

        return mse_values

class MAEMetric:
    def __init__(self, eps=1e-8):
        self.name = "MAE"
        self.eps = eps

    def __call__(self, img1, img2, mask=None):
        assert img1.shape == img2.shape, f"Shape mismatch: {img1.shape} vs {img2.shape}"
        if mask is not None:
            assert mask.shape == img1.shape, f"Invalid mask shape: {mask.shape} {img1.shape}"

        n, *_ = img1.shape
        img1 = img1.reshape(n, -1)
        img2 = img2.reshape(n, -1)
        if mask is not None:
            mask = mask.reshape(n, -1)

        diff = torch.abs(img1 - img2)

        if mask is not None:
            mask = (mask > 0).float()
            mae_values = (diff * mask).sum(dim=[-1]) / (mask.sum(dim=[-1]) + self.eps)
        else:
            mae_values = diff.mean(dim=[-1])

        return mae_values

class PSNRMetric:
    def __init__(self, three_d=False):
        self.name = "PSNR" if not three_d else "PSNR3D"
        self.three_d = three_d
        self.mse_loss = MSEMetric()

    def __call__(self, img1, img2, mask=None):
        assert img1.shape == img2.shape, f"Shape mismatch: {img1.shape} vs {img2.shape}"
        if mask is not None:
            assert mask.shape == img1.shape, f"Invalid mask shape: {mask.shape} {img1.shape}"
        v_max = 1.

        if len(img1.shape) == 5 and not self.three_d:
            mses = []   
            for t in range(img1.shape[2]):
                mses.append(self.mse_loss(img1[:,:,t,:,:], img2[:,:,t,:,:], mask[:,:,t,:,:] if mask is not None else None))
            
            mses = [_mse for _mse in mses if _mse != 0 and not torch.isnan(_mse) and not torch.isinf(_mse)]
            psnrs = [20 * torch.log10(v_max / torch.sqrt(_mse)) for _mse in mses]
            res = torch.tensor(0.0) if len(psnrs) == 0 else sum(psnrs) / len(psnrs)
            return res
        else:
            _mse = self.mse_loss(img1, img2, mask=mask)
            res = 20 * torch.log10(v_max / torch.sqrt(_mse))
            return res


class SSIMMetric:
    def __init__(self, window_size=11):
        self.name = "SSIM"
        self.window_size = window_size

    def __call__(self, img1, img2, mask=None):
        assert img1.shape == img2.shape, f"Shape mismatch: {img1.shape} vs {img2.shape}"
        if mask is not None:
            assert mask.shape[0] == img1.shape[0] and mask.shape[-2:] == img1.shape[-2:], f"Invalid mask shape: {mask.shape}"
            if len(img1.shape) == 5:
                assert mask.shape[2] == img1.shape[2], "Temporal dimension mismatch in mask"

        if len(img1.shape) == 5:
            return torch.stack([self._ssim_3d(img1[:,:,t], img2[:,:,t], mask[:,:,t] if mask is not None and mask.shape[2] > 1 else mask) 
                                for t in range(img1.shape[2])]).mean(0)
        else:
            return self._ssim_2d(img1, img2, mask)

    def _create_window(self, window_size, channel):
        _1D_window = self._gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
        return window

    def _gaussian(self, window_size, sigma):
        gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
        return gauss/gauss.sum()

    def _ssim_2d(self, img1, img2, mask=None):
        (_, channel, _, _) = img1.size()
        window = self._create_window(self.window_size, channel)

        if img1.is_cuda:
            window = window.cuda(img1.get_device())
        window = window.type_as(img1)

        return self._ssim(img1, img2, window, self.window_size, channel, mask)

    def _ssim_3d(self, img1, img2, mask=None):
        return self._ssim_2d(img1, img2, mask)

    def _ssim(self, img1, img2, window, window_size, channel, mask=None):
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if mask is not None:
            mask = F.interpolate(mask, size=ssim_map.shape[2:], mode='nearest')
            ssim_map = ssim_map * mask
            return ssim_map.sum() / mask.sum()
        else:
            return ssim_map.mean()