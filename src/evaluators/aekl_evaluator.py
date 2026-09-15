import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import os 

from ..diffusions.gaussian_diffusion import make_beta_schedule
from ..samplers.spaced_sampler import SpacedSampler
from ..utils import *
from ..metrics.metrics import CompositeMetrics

from .base_evaluator import EvaluationTask


class CalidRecon(EvaluationTask):
    def __init__(self, name, metrics_cfg, n_samples=None):
        super().__init__()
        self.name = name
        self.metrics_cfg = metrics_cfg
        self.n_samples = n_samples
        
    @torch.no_grad()
    def process_batch(self, model, batch, output_dir=None):
        gt = batch['sa']
        reconstruction, *_  = model(gt)
        return gt, reconstruction, None

    @torch.no_grad()
    def compute_metrics(self, reference, sample, mask=None, output_dir=None):
        return CompositeMetrics()(self.metrics_cfg, reference, sample, mask, output_dir)

    @torch.no_grad()
    def evaluate(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        model = self.unwrap_model(model)
        dataloader = DataLoader(dataset, batch_size=bs, shuffle=False, pin_memory=True, drop_last=True)
        key_prefix = f"{mode}/{self.name}"
        model, test_loader = self.accelerator.prepare(model, dataloader)
        model.eval()

        # Initialize an empty DataFrame
        df = pd.DataFrame(columns=['name', 'subject'])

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

                metrics = {key: value.cpu().numpy() for key, value in self.compute_metrics(ref, spl, m_mask, None).items()}
                # Create a new row with subject and dynamic metrics
                new_row = pd.DataFrame({'name': [self.name], 'subject': [subj.cpu().numpy()],  **{k: [v] for k, v in metrics.items()}})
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
