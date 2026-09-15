import numpy as np
import nibabel as nib
from typing import Union, Tuple, List
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

MEAN_SAX_LV_VALUE = 222.7909
MAX_SAX_VALUE = 487.0
MEAN_4CH_LV_VALUE = 224.8285
MAX_4CH_LV_VALUE = 473.0


def normalize_image_with_mean_lv_value(im: Union[np.ndarray, torch.Tensor], mean_value=MEAN_SAX_LV_VALUE, target_value=0.5) -> Union[np.ndarray, torch.Tensor]:
    """ Normalize such that LV pool has value of 0.5. Assumes min value is 0.0. """
    im = im / (mean_value / target_value)
    im = im.clamp(min=0.0, max=1.0)
    return im

def get_2D_slice_bbox_with_fixed_size(segfile: str, bbox_size: List[int] = [128, 128]) \
        -> np.ndarray:  # [Y1, X1, Y2, X2]
    """Find the biggest 2D slice and then crop or padding it into descired bbox_size"""
    
    seg_nii= nib.load(segfile)
    segmentation = seg_nii.dataobj[:]
    if len(segmentation.shape) > 2:
        non_slice_dims = tuple(range(2, len(segmentation.shape)))
        segmentation = segmentation.max(axis=non_slice_dims)
    indices = np.argwhere(segmentation > 0)
    center_indices = (indices.min(0) + indices.max(0)) // 2
    min_indices = center_indices - np.array(bbox_size) // 2
    min_indices = np.maximum(min_indices, 0)
    max_indices = min_indices + np.array(bbox_size)
    bbox = np.concatenate((min_indices, max_indices), axis=0)
    return bbox


def calculate_distances(p1, p2, sqrt=True):
    assert len(p1.shape) == len(p2.shape)
    assert p1.shape[-1] == p2.shape[-1]
    dists = (p1[..., None, :]-p2[..., None, :, :])
    dists = dists * dists
    dists = dists.sum(-1)
    if sqrt:
        dists = dists.sqrt()
    return dists


def interpolate_sa_segs_to_la(sa_seg_file: str, la_file: str, supersample: str, frames: Tuple[int, ...] = (0, )):
    bbox = get_2D_slice_bbox_with_fixed_size(sa_seg_file)
    print("bbox: ", bbox)
    
    ss_nii = nib.load(supersample)
    sa_seg = ss_nii.dataobj[:]
    print("akdfj: ", sa_seg.shape)

    sa_seg_nii = nib.load(sa_seg_file)
    # sa_seg = sa_seg_nii.dataobj[:]

    # add timeframe for 2d
    if len(sa_seg.shape) == 3:
        sa_seg = sa_seg[..., None].transpose(1,2,0,3)

    sa_aff = sa_seg_nii.affine
    la_nii = nib.load(la_file)
    la_shape = la_nii.shape
    la_shape = la_shape if len(la_shape) == 3 else (*la_shape[:2], 1)
    la_aff = la_nii.affine
    print("sa_aff: ", sa_aff)
    print("test_aff: ", sa_seg_nii.header.get_best_affine())
    print("la_aff: ", la_aff)

    scale = sa_seg_nii.shape[2] / sa_seg.shape[2]
    

    spacing = np.diag(sa_seg_nii.header.get_zooms()[:3])
    new_spacing = spacing.copy()
    new_spacing[2, 2] *= scale
    print(new_spacing[2,2])
    sa_aff[:3, :3] = sa_aff[:3, :3] @ np.linalg.inv(spacing) @ new_spacing



    start1 = (sa_seg_nii.shape[0] - sa_seg.shape[0])//2
    start2 = (sa_seg_nii.shape[1] - sa_seg.shape[1])//2
    # cropped = [(start1 , start2, 0), (start1 + sa_seg.shape[0], start2 + sa_seg.shape[1], sa_seg.shape[2])]
    cropped = [(40, 40, 0), (168, 168, 161)]
    # cropped = None
    print("cropped: ", cropped)
    print(sa_seg_nii.shape)
    print(sa_seg.shape)
    print(la_nii.shape)
    print("adapted sa-aff: ", sa_aff)

    

    interps = []
    for f in frames:
        interp_seg = interpolate_seg_to_other_view(sa_seg[..., f], sa_aff, la_shape, la_aff,
                                                   oob_dist_thresh=5, cropped=cropped)
        interps.append(interp_seg)
    return interps


def interpolate_seg_to_other_view(seg, seg_aff, target_shape, target_aff, oob_dist_thresh=10., cropped=None):
    assert len(seg.shape) == 3
    if cropped == None:
        seg_coords = np.meshgrid(*[np.arange(stop, dtype=float) for stop in seg.shape], indexing="ij")
    else: 
        # seg = seg[cropped[0][0]: cropped[1][0], cropped[0][1]: cropped[1][1]]
        seg_coords = np.meshgrid(*[np.arange(start, stop, dtype=float) for start, stop in zip(cropped[0], cropped[1])], indexing="ij")
    seg_coords = np.stack(seg_coords, -1)
    # seg_coords = seg_coords[cropped[0][0]: cropped[1][0], cropped[0][1]: cropped[1][1]]
    seg_coords_ = seg_coords.reshape(-1, 3)
    seg_coords_aug_ = np.concatenate((seg_coords_, np.ones_like(seg_coords_[..., :1])), axis=-1)
    seg_w_coords_aug_ = (seg_aff @ seg_coords_aug_.T).T
    seg_w_coords_ = seg_w_coords_aug_[..., :3]
    seg_ = seg.reshape(-1, 1)

    assert len(target_shape) == 3
    target_coords = np.meshgrid(*[np.arange(i, dtype=float) for i in target_shape], indexing="ij")
    target_coords_ = np.stack(target_coords, -1).reshape(-1, 3)
    target_coords_aug_ = np.concatenate((target_coords_, np.ones_like(target_coords_[..., :1])), axis=-1)
    target_w_coords_aug_ = (target_aff @ target_coords_aug_.T).T
    target_w_coords_ = target_w_coords_aug_[..., :3]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seg_w_coords_ = torch.tensor(seg_w_coords_, device=device)
    target_w_coords_ = torch.tensor(target_w_coords_, device=device)

    closest = []
    is_out_of_bounds = []
    chunk_size = 100
    for i in tqdm(range(0, target_w_coords_.shape[0], chunk_size), desc=f"Interpolating target image {chunk_size} points at a time."):
        dists = calculate_distances(target_w_coords_[i:i+chunk_size], seg_w_coords_)
        closest_idx = dists.argmin(-1)
        closest.append(closest_idx.cpu().numpy())
        oob = dists[np.arange(closest_idx.shape[0]), closest_idx] > oob_dist_thresh
        is_out_of_bounds.append(oob.cpu().numpy())
    closest = np.concatenate(closest, 0)
    is_out_of_bounds = np.concatenate(is_out_of_bounds, 0)

    target_val_ = seg_[closest]
    target_val_[is_out_of_bounds] = -1
    target_val = target_val_.reshape(target_shape)
    return target_val
