import torch.nn as nn
import torch
from monai.losses import DiceLoss
import torch.nn.functional as F
from monai.networks.utils import one_hot
# from pytorch_wavelets import DWTForward, DWTInverse

from .filters import *


class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1)"""
    def __init__(self, eps=1e-6):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        assert x.shape == y.shape, f"shapes do not match with {x.shape} vs {y.shape}"
        b, c, h, w = y.size()
        dim = list(range(1, len(y.shape)))

        loss = torch.sqrt((x - y).pow(2) + self.eps**2).sum(dim=dim)
        return loss/(c*h*w)


class SimpleLoss(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    def forward(self, outputs, noises):
        """
        Args:
            outputs (torch.tensor): A tensor of predicted noise.
                shape = (batch, channels, height, width)
                dtype = torch.float32
            noises (torch.tensor): A tensor of ground truth noise.
                shape = (batch, channels, height, width)
                dtype = torch.float32

        Returns:
            loss (torch.tensor): A tensor of simple loss.
                shape = ()
                dtype = torch.flaot32
        """
        dim=list(range(1, len(noises.shape)))
        loss = (noises - outputs).square().mean(dim=dim)
        return loss


class FFTloss(torch.nn.Module):
    def __init__(self, loss_f = SimpleLoss):
        super(FFTloss, self).__init__()
        self.criterion = loss_f()

    def forward(self, img1, img2):
        zeros=torch.zeros(img1.size()).to(img1.device)
        return self.criterion(torch.fft(torch.stack((img1,zeros),-1),2),torch.fft(torch.stack((img2,zeros),-1),2))


class HFENLoss(nn.Module): # Edge loss with pre_smooth
    """Calculates high frequency error norm (HFEN) between target and
     prediction used to quantify the quality of reconstruction of edges
     and fine features.

     Uses a rotationally symmetric LoG (Laplacian of Gaussian) filter to
     capture edges. The original filter kernel is of size 15×15 pixels,
     and has a standard deviation of 1.5 pixels.
     ks = 2 * int(truncate * sigma + 0.5) + 1, so use truncate=4.5

     HFEN is computed as the norm of the result obtained by LoG filtering the
     difference between the reconstructed and reference images.

    [1]: Ravishankar and Bresler: MR Image Reconstruction From Highly
    Undersampled k-Space Data by Dictionary Learning, 2011
        https://ieeexplore.ieee.org/document/5617283
    [2]: Han et al: Image Reconstruction Using Analysis Model Prior, 2016
        https://www.hindawi.com/journals/cmmm/2016/7571934/

    Parameters
    ----------
    img1 : torch.Tensor or torch.autograd.Variable
        Predicted image
    img2 : torch.Tensor or torch.autograd.Variable
        Target image
    norm: if true, follows [2], who define a normalized version of HFEN.
        If using RelativeL1 criterion, it's already normalized.
    """
    def __init__(self, loss_f=None, kernel='log', kernel_size=15, sigma = 2.5, norm = False): #1.4 ~ 1.5
        super(HFENLoss, self).__init__()
        # can use different criteria
        self.criterion = loss_f
        self.norm = norm
        #can use different kernels like DoG instead:
        if kernel == 'dog':
            kernel = get_dog_kernel(kernel_size, sigma)
        else:
            kernel = get_log_kernel(kernel_size, sigma)
        self.filter = load_filter(kernel=kernel, kernel_size=kernel_size)

    def forward(self, img1, img2):
        self.filter.to(img1.device)
        # HFEN loss
        log1 = self.filter(img1)
        log2 = self.filter(img2)
        hfen_loss = self.criterion(log1, log2)
        if self.norm:
            hfen_loss /= img2.norm()
        return hfen_loss

class HFWaveletLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.xfm = DWTForward(J=1, mode="zero", wave="db1").cuda()

    def forward(self, outputs, predictions):
        low_out, highs_out = self.xfm(outputs)
        low_pred, highs_pred = self.xfm(predictions)
        
        dim_high = list(range(1, len(highs_out[0].shape)))
        dim_low = list(range(1, len(low_out.shape)))

        loss_high = (highs_out[0] - highs_pred[0]).square().mean(dim=dim_high)
        loss_low = (low_out - low_pred).square().mean(dim=dim_low)
        loss = loss_high + 4 * loss_low

        return loss


class VideoSSIMLoss(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.ssim_loss = SSIMLoss()

    def forward(self, pred, target, dim=2, reduced=True, as_loss=True):
        assert pred.shape == target.shape, "given shapes of ssim are not equal"

        vid_loss = []
        for i in range(pred.shape[dim]):
            vid_loss.append(self.ssim_loss(pred[:,0,i,...], target[:,0,i,...], reduced=reduced, as_loss=as_loss)) # b, h ,w 

        return sum(vid_loss) / len(vid_loss)

class SSIMLoss(torch.nn.Module):
    """
    SSIM loss module.
    """

    def __init__(self, win_size: int = 7, k1: float = 0.01, k2: float = 0.03, as_loss: bool = True):
        """
        Args:
            win_size: Window size for SSIM calculation.
            k1: k1 parameter for SSIM calculation.
            k2: k2 parameter for SSIM calculation.
        """
        super().__init__()
        self.win_size = win_size
        self.k1, self.k2 = k1, k2
        self.register_buffer("w", torch.ones(1, 1, win_size, win_size) / win_size**2)
        NP = win_size**2
        self.cov_norm = NP / (NP - 1)
        self.as_loss = as_loss

    def forward(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        reduced: bool = True,
        as_loss: bool = True,
    ):
        assert isinstance(self.w, torch.Tensor)
        if X.is_complex(): X = torch.abs(X)
        if Y.is_complex(): Y = torch.abs(Y)
        data_range = torch.max(torch.max(Y,dim=1)[0], dim=1)[0]

        data_range = data_range[:, None, None, None]
        C1 = (self.k1 * data_range) ** 2
        C2 = (self.k2 * data_range) ** 2
        ux = F.conv2d(X, self.w)  # typing: ignore
        uy = F.conv2d(Y, self.w)  #
        uxx = F.conv2d(X * X, self.w)
        uyy = F.conv2d(Y * Y, self.w)
        uxy = F.conv2d(X * Y, self.w)
        vx = self.cov_norm * (uxx - ux * ux)
        vy = self.cov_norm * (uyy - uy * uy)
        vxy = self.cov_norm * (uxy - ux * uy)
        A1, A2, B1, B2 = (
            2 * ux * uy + C1,
            2 * vxy + C2,
            ux**2 + uy**2 + C1,
            vx + vy + C2,
        )
        D = B1 * B2
        S = (A1 * A2) / D

        if reduced: S = S.mean()
        if as_loss: S = 1 - S
        return S

class DiceCriterion(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.dice_loss = DiceLoss(include_background=False)

    def forward(self, pred, target, as_loss=True):
        loss = self.dice_loss(pred, target)
        if as_loss:
            loss = 1 - loss
        return loss

class TemporalGradLoss(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, flow, mode=1, mask=None):
        dt = flow[:,:, 1:, ...] - flow[:,:, :-1, ...]
        if mode == 2:
            dt = dt[:,:, 1:, ...] - dt[:,:, :-1, ...]
        elif mode == 1:
            pass
        else:
            raise NotImplementedError
        print("dt shape: ", dt.shape)
        eps = 1e-6
        dt = torch.sqrt(dt**2 + eps)
        if mask is not None:
                dt = dt * mask
        return dt.mean()


class SegmentationCriterion(torch.nn.Module):
    def __init__(self, type, loss_weights=None, include_background=False):
        super().__init__()
        
        if type == 'dice':
            self.loss_fct = DiceLoss(reduction='none', include_background=include_background)
        else:
            raise NotImplementedError(f'Loss function {type} is not implemented for segmentation')
    
    def forward(self, pred, target, mask=None, one_hot_enc=True, num_classes=None):
        if one_hot_enc == True and num_classes == None: print("when using one hot, you have to specify the number of classes to encode")
        assert pred.shape == target.shape, f"shapes of pred and target do not match with {pred.shape} {target.shape}"

        if one_hot_enc:
            target = one_hot(target, num_classes=num_classes)
            pred = one_hot(pred, num_classes=num_classes)
        mask = torch.ones_like(pred, dtype=torch.int32)
        mask[:, :, 1, ...] = 0
        mask_ = mask.view(*mask.shape[:2], -1)
        pred_ = pred.view(*pred.shape[:2], -1)
        target_ = target.view(*target.shape[:2], -1)
        loss = 0.0
        for i in range(pred_.shape[0]):
            loss += self.loss_fct(pred_ * mask_, target_ * mask_).squeeze()
        loss = loss / pred.shape[0]
        dice = 1 - loss.detach()
        return loss.mean(), dice.mean(dim=0)
    


class AveragedHausdorffLoss(nn.Module):
    def __init__(self):
        super(nn.Module, self).__init__()

    def forward(self, set1, set2):
        """
        Compute the Averaged Hausdorff Distance function
         between two unordered sets of points (the function is symmetric).
         Batches are not supported, so squeeze your inputs first!
        :param set1: Tensor where each row is an N-dimensional point.
        :param set2: Tensor where each row is an N-dimensional point.
        :return: The Averaged Hausdorff Distance between set1 and set2.
        """

        assert set1.ndimension() == 2, 'got %s' % set1.ndimension()
        assert set2.ndimension() == 2, 'got %s' % set2.ndimension()

        assert set1.size()[1] == set2.size()[1], \
            'The points in both sets must have the same number of dimensions, got %s and %s.'\
            % (set2.size()[1], set2.size()[1])

        d2_matrix = cdist(set1, set2)

        # Modified Chamfer Loss
        term_1 = torch.mean(torch.min(d2_matrix, 1)[0])
        term_2 = torch.mean(torch.min(d2_matrix, 0)[0])

        res = term_1 + term_2

        return res


class WeightedHausdorffDistance(nn.Module):
    def __init__(self,
                 resized_height, resized_width,
                 return_2_terms=False,
                 device=torch.device('cpu')):
        """
        :param resized_height: Number of rows in the image.
        :param resized_width: Number of columns in the image.
        :param return_2_terms: Whether to return the 2 terms
                               of the WHD instead of their sum.
                               Default: False.
        :param device: Device where all Tensors will reside.
        """
        super(nn.Module, self).__init__()

        # Prepare all possible (row, col) locations in the image
        self.height, self.width = resized_height, resized_width
        self.resized_size = torch.tensor([resized_height,
                                          resized_width],
                                         dtype=torch.get_default_dtype(),
                                         device=device)
        self.max_dist = math.sqrt(resized_height**2 + resized_width**2)
        self.n_pixels = resized_height * resized_width
        self.all_img_locations = torch.from_numpy(cartesian([np.arange(resized_height),
                                                             np.arange(resized_width)]))
        # Convert to appropiate type
        self.all_img_locations = torch.tensor(self.all_img_locations,
                                              dtype=torch.get_default_dtype()).to(device)

        self.return_2_terms = return_2_terms

    def forward(self, prob_map, gt, orig_sizes):
        """
        Compute the Weighted Hausdorff Distance function
         between the estimated probability map and ground truth points.
        The output is the WHD averaged through all the batch.

        :param prob_map: (B x H x W) Tensor of the probability map of the estimation.
                         B is batch size, H is height and W is width.
                         Values must be between 0 and 1.
        :param gt: List of Tensors of the Ground Truth points.
                   Must be of size B as in prob_map.
                   Each element in the list must be a 2D Tensor,
                   where each row is the (y, x), i.e, (row, col) of a GT point.
        :param orig_sizes: Bx2 Tensor containing the size of the original images.
                           B is batch size. The size must be in (height, width) format.
        :param orig_widths: List of the original width for each image in the batch.
        :return: Single-scalar Tensor with the Weighted Hausdorff Distance.
                 If self.return_2_terms=True, then return a tuple containing
                 the two terms of the Weighted Hausdorff Distance. 
        """

        _assert_no_grad(gt)

        assert prob_map.dim() == 3, 'The probability map must be (B x H x W)'
        assert prob_map.size()[1:3] == (self.height, self.width), \
            'You must configure the WeightedHausdorffDistance with the height and width of the ' \
            'probability map that you are using, got a probability map of size %s'\
            % str(prob_map.size())

        batch_size = prob_map.shape[0]
        assert batch_size == len(gt)

        terms_1 = []
        terms_2 = []
        for b in range(batch_size):

            # One by one
            prob_map_b = prob_map[b, :, :]
            gt_b = gt[b]
            orig_size_b = orig_sizes[b, :]
            norm_factor = (orig_size_b/self.resized_size).unsqueeze(0)

            # Pairwise distances between all possible locations and the GTed locations
            n_gt_pts = gt_b.size()[0]
            normalized_x = norm_factor.repeat(self.n_pixels, 1) *\
                self.all_img_locations
            normalized_y = norm_factor.repeat(len(gt_b), 1)*gt_b
            d_matrix = cdist(normalized_x, normalized_y)

            # Reshape probability map as a long column vector,
            # and prepare it for multiplication
            p = prob_map_b.view(prob_map_b.nelement())
            n_est_pts = p.sum()
            p_replicated = p.view(-1, 1).repeat(1, n_gt_pts)

            eps = 1e-6
            alpha = 4

            # Weighted Hausdorff Distance
            term_1 = (1 / (n_est_pts + eps)) * \
                torch.sum(p * torch.min(d_matrix, 1)[0])
            d_div_p = torch.min((d_matrix + eps) /
                                (p_replicated**alpha + eps / self.max_dist), 0)[0]
            d_div_p = torch.clamp(d_div_p, 0, self.max_dist)
            term_2 = torch.mean(d_div_p, 0)

            # terms_1[b] = term_1
            # terms_2[b] = term_2
            terms_1.append(term_1)
            terms_2.append(term_2)

        terms_1 = torch.stack(terms_1)
        terms_2 = torch.stack(terms_2)

        if self.return_2_terms:
            res = terms_1.mean(), terms_2.mean()
        else:
            res = terms_1.mean() + terms_2.mean()

        return res