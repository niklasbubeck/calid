
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import os 
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import time
from ..diffusions.gaussian_diffusion import make_beta_schedule
from ..samplers.spaced_sampler import SpacedSampler
from ..utils import *
from ..metrics.metrics import CompositeMetrics

from .base_evaluator import EvaluationTask

def clean_value(x):
    if isinstance(x, str) and x.lower() == 'nan':
        return np.nan
    try:
        float_x = float(x)
        return np.nan if np.isinf(float_x) else float_x
    except ValueError:
        return x

class CalidRecon(EvaluationTask):
    def __init__(self, name, metrics_cfg, sampler_cfg, interpolator_cfg, n_samples=None, steps=64, encode=False, alpha=0.5):
        super().__init__()
        self.name = name
        self.metrics_cfg = metrics_cfg
        betas = make_beta_schedule(**sampler_cfg)
        self.sampler = SpacedSampler(betas)
        self.interpolator = instantiate_from_config(interpolator_cfg)
        self.n_samples = n_samples
        self.steps = steps
        self.encode = encode
        self.alpha = alpha

    @torch.no_grad()
    def process_batch(self, model, batch, output_dir=None):
        model = self.unwrap_model(model).eval()
        if not self.encode: 
            noise = torch.randn_like(batch["sa"], device=self.device)
            noise = model.vae_encode(noise)
            noise = torch.randn_like(noise, device=self.device)
        else: 
            noise = None
        subjects, gt_recons, sample_recons, x0pred = model.sample(batch, self.sampler, self.interpolator, self.device, steps=self.steps, noise=noise)
        
        return gt_recons, sample_recons, None

    @torch.no_grad()
    def compute_metrics(self, *args, **kwargs):
        return CompositeMetrics()(self.metrics_cfg, *args, **kwargs)

    @torch.no_grad()
    def evaluate(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        model = self.unwrap_model(model)
        dataloader = DataLoader(dataset, batch_size=bs, shuffle=False, pin_memory=True, drop_last=True)
        key_prefix = f"{mode}/{self.name}"
        model, test_loader = self.accelerator.prepare(model, dataloader)
        model.eval()

        # Initialize an empty DataFrame
        df = pd.DataFrame(columns=['name', 'subject', 'num_iter', 'gen_order', 'mask_ratio'])

        sample_ctr = 0
        for i, batch in tqdm(enumerate(test_loader), total=len(test_loader)):
            if self.n_samples is not None and sample_ctr >= self.n_samples:
                break
            subject = batch['sbj']
            
            reference, sample, metric_mask = self.process_batch(model, batch, output_dir=output_dir)

            if normalize:
                sample = sample / 2 + 0.5
                reference = reference / 2 + 0.5
            sample, reference = sample.clamp(0, 1), reference.clamp(0, 1)

            # gather from all devices 
            reference, sample, subject = self.accelerator.gather(reference), self.accelerator.gather(sample), self.accelerator.gather(subject)
            metric_mask = self.accelerator.gather(metric_mask) if metric_mask is not None else None
            ref_wandb, sample_wandb = [], []

            for i in range(len(reference)):
                if self.n_samples is not None and sample_ctr >= self.n_samples:
                    break
                sample_ctr += 1

                ref = reference[i].unsqueeze(0).to(self.device)
                spl = sample[i].unsqueeze(0).to(self.device)
                subj = subject[i]
                m_mask = metric_mask[i].unsqueeze(0).to(self.device) if metric_mask is not None else None

                if len(sample_wandb) < 32:
                    sample_wandb.append(spl)
                    ref_wandb.append(ref)

                metrics = {key: value.cpu().numpy() for key, value in self.compute_metrics(gt=ref, pred=spl, mask=m_mask, fake_path=None).items()}
                # Create a new row with subject and dynamic metrics
                new_row = pd.DataFrame({'name': [self.name], 'subject': [subj.cpu().numpy()], 'num_iter': [self.steps], **{k: [v] for k, v in metrics.items()}})
                # Concatenate the new row to the DataFrame
                df = pd.concat([df, new_row], ignore_index=True)
                # save intermediate results to disk 
                if output_dir is not None and self.is_main:
                    os.makedirs(output_dir, exist_ok=True)
                    df.to_csv(os.path.join(output_dir, f"{self.name}_metrics.csv"), index=False)

                if output_dir is not None and self.is_main:
                    # Save the GIFs to disk
                    self.save_to_disk(os.path.join(output_dir, self.name, "sample", f"{subj}", "sample.gif"), spl)
                    self.save_to_disk(os.path.join(output_dir, self.name, "reference", f"{subj}", "reference.gif"), ref)
                    if m_mask is not None:
                        self.save_to_disk(os.path.join(output_dir, self.name, "mask", f"{subj}", "mask.gif"), m_mask)
                        self.save_to_disk(os.path.join(output_dir, self.name, "mask", f"{subj}", "condition_in.gif"), spl * torch.logical_not(m_mask))
                        self.save_to_disk(os.path.join(output_dir, self.name, "mask", f"{subj}", "masked_brain_out.gif"), spl * m_mask)
            del reference, sample, metric_mask
            torch.cuda.empty_cache()

        if output_dir is not None:
            gen_metrics = self.compute_metrics(None, None, None, os.path.join(output_dir, self.name, "sample"))
        else: 
            gen_metrics = {}
        # Ensure 'subject' is the first column
        cols = ['subject'] + [col for col in df.columns if col != 'subject']
        df = df[cols]

        # Calculate mean over all subjects
        mean_metrics = df[metrics.keys()].mean()
        mean_metrics = {**mean_metrics, **gen_metrics}
        if wandb_log and self.is_main:
            vid = torch.cat([torch.cat(ref_wandb, dim=0), torch.cat(sample_wandb, dim=0)], dim=-2)
            self.save_to_wandb(vid, f"{key_prefix}")
            # Log mean metrics to wandb
            self.accelerator.log({f"{key_prefix}/{k}": v for k, v in mean_metrics.items()}, step=step)

        # Save the full DataFrame to a CSV file
        if output_dir is not None and self.is_main:
            df.to_csv(os.path.join(output_dir, f"{self.name}_metrics.csv"), index=False)

        # Get the non-metric columns (assuming they're the same for all rows)
        non_metric_columns = [col for col in df.columns if col not in metrics.keys()]

        # Create a dictionary for the new DataFrame
        merged_data = {col: [df[col].iloc[0]] for col in non_metric_columns}

        # Add the mean values for the metrics
        for metric in list(metrics.keys()) + list(gen_metrics.keys()):
            merged_data[metric] = [mean_metrics[metric]]

        # Create the new DataFrame with the merged row
        merged_df = pd.DataFrame(merged_data)
        return merged_df, mean_metrics


    def __call__(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        result = self.evaluate(model, dataset, bs, mode, output_dir=output_dir, wandb_log=wandb_log, normalize=normalize, step=step)
        return result


class CalidVAERecon(CalidRecon):
    def __init__(self, name, metrics_cfg, sampler_cfg, interpolator_cfg, n_samples=None, steps=64, encode=False):
        super().__init__(name, metrics_cfg, sampler_cfg, interpolator_cfg, n_samples, steps, encode)

    @torch.no_grad()
    def process_batch(self, model, batch, output_dir=None):
        model = self.unwrap_model(model).eval()
        gt = batch["sa"]
        enc = model.vae_encode(gt)
        dec = model.vae_decode(enc) 

        return gt, dec, None    

class CalidInter(CalidRecon):
    @torch.no_grad()
    def process_batch(self, model, batch, output_dir=None):
        model = self.unwrap_model(model).eval()
        sa_seg = batch["sa_seg"]
        if not self.encode: 
            noise = torch.randn_like(batch["sa"], device=self.device)
            noise = model.vae_encode(noise)
            noise = torch.randn_like(noise, device=self.device)
        else: 
            noise = None
        # noise = None
        start_time = time.time()
        print("alpha: ", self.alpha)
        subjects, gt_recons, sample_recons, x0pred = model.interpolate(batch, self.sampler, self.interpolator, self.device, clip_denoised=False, steps=self.steps, noise=noise, alpha=self.alpha)
        elapsed_time = time.time() - start_time
        # print(f"Interpolation time: {elapsed_time:.5f} seconds")
        
        return gt_recons, sample_recons, None
    
class CalidInterSegmentation(CalidInter):
    def __init__(self, name, seg_model_cfg, metrics_cfg, sampler_cfg, interpolator_cfg, n_samples=None, steps=64, encode=False):
        super().__init__(name, metrics_cfg, sampler_cfg, interpolator_cfg, n_samples, steps, encode)
        self.seg_model = instantiate_from_config(seg_model_cfg).to(self.device)

    def process_batch(self, model, batch, output_dir=None):
        seg_sa = batch['sa_seg']
        num_classes = seg_sa.shape[1]
        gt_recons, sample_recons, masks = super().process_batch(model, batch, output_dir)
        seg_pred = self.seg_model(gt_recons)
        seg_pred = F.softmax(seg_pred, dim=1)
        seg_pred = torch.argmax(seg_pred, dim=1).unsqueeze(1).float()

        return seg_sa, seg_pred, None

    @torch.no_grad()
    def evaluate(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        model = self.unwrap_model(model)
        dataloader = DataLoader(dataset, batch_size=bs, shuffle=False, pin_memory=True, drop_last=True)
        key_prefix = f"{mode}/{self.name}"
        model, test_loader = self.accelerator.prepare(model, dataloader)
        model.eval()

        # Initialize an empty DataFrame
        df = pd.DataFrame(columns=['name', 'subject', 'num_iter'])

        sample_ctr = 0
        for i, batch in tqdm(enumerate(test_loader), total=len(test_loader)):
            if self.n_samples is not None and sample_ctr >= self.n_samples:
                break
            subject = batch['sbj']
            
            reference, sample, metric_mask = self.process_batch(model, batch, output_dir=output_dir)

            # gather from all devices 
            reference, sample, subject = self.accelerator.gather(reference), self.accelerator.gather(sample), self.accelerator.gather(subject)
            metric_mask = self.accelerator.gather(metric_mask) if metric_mask is not None else None
            ref_wandb, sample_wandb = [], []

            for i in range(len(reference)):
                if self.n_samples is not None and sample_ctr >= self.n_samples:
                    break
                sample_ctr += 1

                ref = reference[i].unsqueeze(0).to(self.device)
                spl = sample[i].unsqueeze(0).to(self.device)
                subj = subject[i]
                m_mask = metric_mask[i].unsqueeze(0).to(self.device) if metric_mask is not None else None

                if len(sample_wandb) < 32:
                    sample_wandb.append(spl)
                    ref_wandb.append(ref)

                metrics = {key: value.cpu().numpy() for key, value in self.compute_metrics(gt=ref, pred=spl, mask=m_mask, fake_path=None).items()}
                # Create a new row with subject and dynamic metrics
                new_row = pd.DataFrame({'name': [self.name], 'subject': [subj.cpu().numpy()], 'num_iter': [self.steps], **{k: [v] for k, v in metrics.items()}})
                # Concatenate the new row to the DataFrame
                df = pd.concat([df, new_row], ignore_index=True)
                # save intermediate results to disk 
                if output_dir is not None and self.is_main:
                    os.makedirs(output_dir, exist_ok=True)
                    df.to_csv(os.path.join(output_dir, f"{self.name}_metrics.csv"), index=False)

                if output_dir is not None and self.is_main:
                    # Save the GIFs to disk
                    self.save_to_disk(os.path.join(output_dir, self.name, "sample", f"{subj}", "sample.gif"), spl / 4.)
                    self.save_to_disk(os.path.join(output_dir, self.name, "reference", f"{subj}", "reference.gif"), ref / 4.)
                    if m_mask is not None:
                        self.save_to_disk(os.path.join(output_dir, self.name, "mask", f"{subj}", "mask.gif"), m_mask)
                        self.save_to_disk(os.path.join(output_dir, self.name, "mask", f"{subj}", "condition_in.gif"), spl * torch.logical_not(m_mask))
                        self.save_to_disk(os.path.join(output_dir, self.name, "mask", f"{subj}", "masked_brain_out.gif"), spl * m_mask)
            del reference, sample, metric_mask
            torch.cuda.empty_cache()

        if output_dir is not None:
            gen_metrics = self.compute_metrics(None, None, None, os.path.join(output_dir, self.name, "sample"))
        else: 
            gen_metrics = {}
        # Ensure 'subject' is the first column
        cols = ['subject'] + [col for col in df.columns if col != 'subject']
        df = df[cols]

        # Calculate mean over all subjects
        df_clean = df.applymap(clean_value)
        # Now drop the rows with NaN values
        df = df_clean.dropna()
        mean_metrics = df[metrics.keys()].mean()
        mean_metrics = {**mean_metrics, **gen_metrics}
        if wandb_log and self.is_main:
            vid = torch.cat([torch.cat(ref_wandb, dim=0), torch.cat(sample_wandb, dim=0)], dim=-2)
            self.save_to_wandb(vid, f"{key_prefix}")
            # Log mean metrics to wandb
            self.accelerator.log({f"{key_prefix}/{k}": v for k, v in mean_metrics.items()}, step=step)

        # Save the full DataFrame to a CSV file
        if output_dir is not None and self.is_main:
            df.to_csv(os.path.join(output_dir, f"{self.name}_metrics.csv"), index=False)

        # Get the non-metric columns (assuming they're the same for all rows)
        non_metric_columns = [col for col in df.columns if col not in metrics.keys()]

        # Create a dictionary for the new DataFrame
        merged_data = {col: [df[col].iloc[0]] for col in non_metric_columns}

        # Add the mean values for the metrics
        for metric in list(metrics.keys()) + list(gen_metrics.keys()):
            merged_data[metric] = [mean_metrics[metric]]

        # Create the new DataFrame with the merged row
        merged_df = pd.DataFrame(merged_data)
        return merged_df, mean_metrics

class CalidReconSegmentation(CalidRecon):
    def __init__(self, name, seg_model_cfg, metrics_cfg, sampler_cfg, interpolator_cfg, n_samples=None, steps=64, encode=False):
        super().__init__(name, metrics_cfg, sampler_cfg, interpolator_cfg, n_samples, steps, encode)
        self.seg_model = instantiate_from_config(seg_model_cfg).to(self.device)

    def process_batch(self, model, batch, output_dir=None):
        seg_sa = batch['sa_seg']
        num_classes = seg_sa.shape[1]
        gt_recons, sample_recons, masks = super().process_batch(model, batch, output_dir)
        seg_pred = self.seg_model(sample_recons)
        seg_pred = F.softmax(seg_pred, dim=1)
        seg_pred = torch.argmax(seg_pred, dim=1).unsqueeze(1).float()

        return seg_sa, seg_pred, None

    @torch.no_grad()
    def evaluate(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        model = self.unwrap_model(model)
        dataloader = DataLoader(dataset, batch_size=bs, shuffle=False, pin_memory=True, drop_last=True)
        key_prefix = f"{mode}/{self.name}"
        model, test_loader = self.accelerator.prepare(model, dataloader)
        model.eval()

        # Initialize an empty DataFrame
        df = pd.DataFrame(columns=['name', 'subject', 'num_iter'])

        sample_ctr = 0
        for i, batch in tqdm(enumerate(test_loader), total=len(test_loader)):
            if self.n_samples is not None and sample_ctr >= self.n_samples:
                break
            subject = batch['sbj']
            
            reference, sample, metric_mask = self.process_batch(model, batch, output_dir=output_dir)

            # gather from all devices 
            reference, sample, subject = self.accelerator.gather(reference), self.accelerator.gather(sample), self.accelerator.gather(subject)
            metric_mask = self.accelerator.gather(metric_mask) if metric_mask is not None else None
            ref_wandb, sample_wandb = [], []

            for i in range(len(reference)):
                if self.n_samples is not None and sample_ctr >= self.n_samples:
                    break
                sample_ctr += 1

                ref = reference[i].unsqueeze(0).to(self.device)
                spl = sample[i].unsqueeze(0).to(self.device)
                subj = subject[i]
                m_mask = metric_mask[i].unsqueeze(0).to(self.device) if metric_mask is not None else None

                if len(sample_wandb) < 32:
                    sample_wandb.append(spl)
                    ref_wandb.append(ref)

                metrics = {key: value.cpu().numpy() for key, value in self.compute_metrics(gt=ref, pred=spl, mask=m_mask, fake_path=None).items()}
                # Create a new row with subject and dynamic metrics
                new_row = pd.DataFrame({'name': [self.name], 'subject': [subj.cpu().numpy()], 'num_iter': [self.steps], **{k: [v] for k, v in metrics.items()}})
                # Concatenate the new row to the DataFrame
                df = pd.concat([df, new_row], ignore_index=True)
                # save intermediate results to disk 
                if output_dir is not None and self.is_main:
                    os.makedirs(output_dir, exist_ok=True)
                    df.to_csv(os.path.join(output_dir, f"{self.name}_metrics.csv"), index=False)

                if output_dir is not None and self.is_main:
                    # Save the GIFs to disk
                    self.save_to_disk(os.path.join(output_dir, self.name, "sample", f"{subj}", "sample.gif"), spl / 4.)
                    self.save_to_disk(os.path.join(output_dir, self.name, "reference", f"{subj}", "reference.gif"), ref / 4.)
                    if m_mask is not None:
                        self.save_to_disk(os.path.join(output_dir, self.name, "mask", f"{subj}", "mask.gif"), m_mask)
                        self.save_to_disk(os.path.join(output_dir, self.name, "mask", f"{subj}", "condition_in.gif"), spl * torch.logical_not(m_mask))
                        self.save_to_disk(os.path.join(output_dir, self.name, "mask", f"{subj}", "masked_brain_out.gif"), spl * m_mask)
            del reference, sample, metric_mask
            torch.cuda.empty_cache()

        if output_dir is not None:
            gen_metrics = self.compute_metrics(None, None, None, os.path.join(output_dir, self.name, "sample"))
        else: 
            gen_metrics = {}
        # Ensure 'subject' is the first column
        cols = ['subject'] + [col for col in df.columns if col != 'subject']
        df = df[cols]

        # Calculate mean over all subjects
        df_clean = df.applymap(clean_value)
        # Now drop the rows with NaN values
        df = df_clean.dropna()
        mean_metrics = df[metrics.keys()].mean()
        mean_metrics = {**mean_metrics, **gen_metrics}
        if wandb_log and self.is_main:
            vid = torch.cat([torch.cat(ref_wandb, dim=0), torch.cat(sample_wandb, dim=0)], dim=-2)
            self.save_to_wandb(vid, f"{key_prefix}")
            # Log mean metrics to wandb
            self.accelerator.log({f"{key_prefix}/{k}": v for k, v in mean_metrics.items()}, step=step)

        # Save the full DataFrame to a CSV file
        if output_dir is not None and self.is_main:
            df.to_csv(os.path.join(output_dir, f"{self.name}_metrics.csv"), index=False)

        # Get the non-metric columns (assuming they're the same for all rows)
        non_metric_columns = [col for col in df.columns if col not in metrics.keys()]

        # Create a dictionary for the new DataFrame
        merged_data = {col: [df[col].iloc[0]] for col in non_metric_columns}

        # Add the mean values for the metrics
        for metric in list(metrics.keys()) + list(gen_metrics.keys()):
            merged_data[metric] = [mean_metrics[metric]]

        # Create the new DataFrame with the merged row
        merged_df = pd.DataFrame(merged_data)
        return merged_df, mean_metrics
    

class CalidSuperSample(EvaluationTask):
    def __init__(self, name, seg_model_cfg, metrics_cfg, sampler_cfg, interpolator_cfg, n_samples=None, steps=64, scale=3, encode=False):
        super().__init__()
        self.name = name
        self.seg_model = instantiate_from_config(seg_model_cfg).to(self.device)
        self.metrics_cfg = metrics_cfg
        betas = make_beta_schedule(**sampler_cfg)
        self.sampler = SpacedSampler(betas)
        self.interpolator = instantiate_from_config(interpolator_cfg)
        self.n_samples = n_samples
        self.steps = steps
        self.encode = encode
        self.scale = scale

    def process_batch(self, model, batch, output_dir=None):
        seg_sa = batch['sa_seg']
        num_classes = seg_sa.shape[1]
        gt_recons, sample_recons, masks = super().process_batch(model, batch, output_dir)
        seg_pred = self.seg_model(sample_recons)
        seg_pred = F.softmax(seg_pred, dim=1)
        seg_pred = torch.argmax(seg_pred, dim=1).unsqueeze(1).float()

        return seg_sa, seg_pred, None

    @torch.no_grad()
    def evaluate(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        model = self.unwrap_model(model)
        dataloader = DataLoader(dataset, batch_size=bs, shuffle=False, pin_memory=True, drop_last=True)
        key_prefix = f"{mode}/{self.name}"
        model, test_loader = self.accelerator.prepare(model, dataloader)
        model.eval()

        # Initialize an empty DataFrame
        df = pd.DataFrame(columns=['name', 'subject', 'num_iter', 'gen_order', 'mask_ratio'])

        sample_ctr = 0
        for iter, batch in tqdm(enumerate(test_loader), total=len(test_loader)):
            sa, sa_affine, sa_zoom, la2, la2_affine, la3, la3_affine, la4, la4_affine, cropped, sbj = batch["sa"], batch['sa_affine'], batch['sa_zoom'], batch['la2'], batch['la2_affine'], batch['la3'], batch['la3_affine'], batch['la4'], batch['la4_affine'], batch['cropped'], batch['sbj']
            las = [la2, la3, la4]
            las_affines = [la2_affine, la3_affine, la4_affine]
            las_string = ["la2", "la3", "la4"]
            segmentations = []
            shape = list(sa.shape[2:])
            shape[0] = 60
            shape = tuple(shape)
            sa_ss =  model.upsample(sa, self.sampler, self.interpolator, self.device, scale=self.scale, clip_denoised=False, steps=self.steps)
            # sa_ss = F.interpolate(sa, size=shape, mode='trilinear', align_corners=True)
            
            for i in range(sa_ss.shape[2]):
                seg = self.seg_model(sa_ss[:,:,i,:,:])
                seg_pred = F.softmax(seg, dim=1)
                segmentations.append(seg_pred)

            segmentations = torch.stack(segmentations, dim=2).permute(0,2,3,4,1)
            segmentation = np.argmax(segmentations.cpu().numpy(), axis=-1)  # Convert to class labels (shape: [D, H, W])
            #save niftis and vtks
            for i, heart in enumerate(sa_ss): 
                sbj = sbj[i]
                scale = sa[i].shape[1]/ sa_ss[i].shape[1]
                new_spacing = sa_zoom.clone()
                new_spacing[i, 2, 2] *= scale
                sa_affine[i, :3, :3] = sa_affine[i, :3, :3] @ torch.linalg.inv(sa_zoom[i]) @ new_spacing
                
                # print("sa_ss: ", sa_ss.shape)
                n_slices = sa_ss.shape[2]
                nifti_img = nib.Nifti1Image(sa_ss[i,...].mean(0).permute(1,2,0).cpu().numpy(), sa_affine[i].cpu().numpy(), dtype=np.int64)
                os.makedirs(os.path.join(output_dir, "videos", "superresolution", f"{sbj.item()}"), exist_ok=True)
                nib.save(nifti_img, os.path.join(output_dir, "videos", "superresolution", f"{sbj.item()}", 'superresolution.nii'))
                
                # print(segmentation.shape)
                nifti_img = nib.Nifti1Image(segmentation[i].transpose(1,2,0), sa_affine[i].cpu().numpy(), dtype=np.int64)
                nib.save(nifti_img, os.path.join(output_dir, "videos", "superresolution", f"{sbj.item()}", 'superresolution_segmentation.nii'))

                # make transformations to long axis and measure metrics 
                for j, (la, la_affine, la_string) in enumerate(zip(las, las_affines, las_string)):
                    la = la[i]
                    la_affine = la_affine[i]
                    h1, w1, h2, w2 = cropped[i]
                    crop = [(h1, w1, 0), (h2, w2, sa_ss[i].shape[1])]
                    interp = interpolate_seg_to_other_view(sa_ss[i,1,...].permute(1,2,0).cpu().numpy(), sa_affine[i].cpu().numpy(), la[...,None].shape, la_affine.cpu().numpy(),
                                                    oob_dist_thresh=10, cropped=crop)

                    plt.imsave(os.path.join(output_dir, "videos", "superresolution", f"{sbj.item()}" ,f"{la_string}_transformed.png"), interp[...,0], cmap='gray')
                    plt.imsave(os.path.join(output_dir, "videos", "superresolution", f"{sbj.item()}" ,f"{la_string}.png"), la.cpu().numpy(), cmap='gray')

            df.to_csv(os.path.join(output_dir, "videos", "superresolution" ,f"data.csv"))

        return df, {}

    def __call__(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        result = self.evaluate(model, dataset, bs, mode, output_dir=output_dir, wandb_log=wandb_log, normalize=normalize, step=step)
        return result