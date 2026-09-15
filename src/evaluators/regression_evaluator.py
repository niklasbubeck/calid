import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd

from .base_evaluator import EvaluationTask
from ..trainers.base_trainer import custom_collate_fn
from ..diffusions.gaussian_diffusion import make_beta_schedule
from ..samplers.spaced_sampler import SpacedSampler
from ..utils import *
from ..metrics.metrics import CompositeMetrics


class PhenotypeRegressionEvaluator(EvaluationTask):
    """
    Evaluator for phenotype regression.

    - Assumes model output shape: (B, num_phenotypes)
    - Only saves a CSV/DataFrame with predictions & targets (no images)
    - Logs per-phenotype metrics to wandb (via accelerator.log)
    """

    def __init__(self, name, metrics_cfg=None, n_samples=None, input_key="data"):
        super().__init__()
        self.name = name
        self.metrics_cfg = metrics_cfg  # kept for API compatibility, currently unused
        self.n_samples = n_samples
        self.input_key = input_key

    @torch.no_grad()
    def process_batch(self, model, batch):
        # Support both 'sa' and 'volume' keys for inputs
        x, phenotypes = batch[self.input_key], batch["phenotypes"]
        pred = model(x.float())                   # (B, num_phenotypes)
        return phenotypes.float(), pred

    @torch.no_grad()
    def evaluate(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        model = self.unwrap_model(model)
        # Use the same custom_collate_fn as in training to filter out None / NaN samples
        dataloader = DataLoader(
            dataset,
            batch_size=bs,
            shuffle=False,
            pin_memory=True,
            drop_last=True,
            collate_fn=custom_collate_fn,
        )
        key_prefix = f"{mode}/{self.name}"
        model, test_loader = self.accelerator.prepare(model, dataloader)
        model.eval()

        all_targets = []
        all_preds = []
        all_subjects = []

        sample_ctr = 0
        for _, batch in tqdm(enumerate(test_loader), total=len(test_loader)):
            if self.n_samples is not None and sample_ctr >= self.n_samples:
                break
            # Subject ID can be stored under 'sbj' (most common) or 'subject'
            if "sbj" in batch:
                subject = batch["sbj"]
            elif "subject" in batch:
                subject = batch["subject"]
            else:
                print("Batch must contain 'sbj' or 'subject' for subject identifiers.")
                continue

            targets, preds = self.process_batch(model, batch)

            # gather from all devices
            targets = self.accelerator.gather(targets)
            preds = self.accelerator.gather(preds)
            subject = self.accelerator.gather(subject)

            batch_size = preds.size(0)
            for i in range(batch_size):
                if self.n_samples is not None and sample_ctr >= self.n_samples:
                    break
                sample_ctr += 1
                all_targets.append(targets[i].cpu())
                all_preds.append(preds[i].cpu())
                all_subjects.append(subject[i].cpu())

            torch.cuda.empty_cache()

        if len(all_preds) == 0:
            # Nothing evaluated
            return pd.DataFrame(), {}

        targets = torch.stack(all_targets, dim=0)   # (N, P)
        preds = torch.stack(all_preds, dim=0)       # (N, P)
        subjects = torch.stack(all_subjects, dim=0) # (N,)

        num_phenos = targets.shape[1]

        # Try to get phenotype names from the dataset, fall back to generic names
        base_dataset = getattr(dataset, "dataset", dataset)
        phenotype_names = getattr(base_dataset, "phenotypes", None)
        if phenotype_names is None or len(phenotype_names) != num_phenos:
            phenotype_names = [f"pheno_{i}" for i in range(num_phenos)]

        # Build a single DataFrame containing all phenotypes
        data = {"subject": subjects.numpy()}
        for j, name in enumerate(phenotype_names):
            data[f"{name}_target"] = targets[:, j].numpy()
            data[f"{name}_pred"] = preds[:, j].numpy()

        df = pd.DataFrame(data)

        # Compute simple metrics per phenotype (MSE and MAE)
        metrics = {}
        for j, name in enumerate(phenotype_names):
            t = targets[:, j]
            p = preds[:, j]
            mse = torch.mean((p - t) ** 2).item()
            mae = torch.mean(torch.abs(p - t)).item()
            metrics[f"{name}_mse"] = mse
            metrics[f"{name}_mae"] = mae

        # Log per-phenotype metrics to wandb (no images)
        if wandb_log and self.is_main:
            log_dict = {f"{key_prefix}/{k}": v for k, v in metrics.items()}
            self.accelerator.log(log_dict, step=step)

        # Save the full DataFrame with all phenotypes to CSV
        if output_dir is not None and self.is_main:
            os.makedirs(output_dir, exist_ok=True)
            df.to_csv(os.path.join(output_dir, f"{self.name}_results.csv"), index=False)
            print("Saved results to: ", os.path.join(output_dir, f"{self.name}_results.csv"))

        return df, metrics

    def __call__(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        return self.evaluate(model, dataset, bs, mode, output_dir=output_dir, wandb_log=wandb_log, normalize=normalize, step=step)


class UpsampledPhenotypeRegressionEvaluator(EvaluationTask):
    """
    Evaluator for phenotype regression.

    - Assumes model output shape: (B, num_phenotypes)
    - Only saves a CSV/DataFrame with predictions & targets (no images)
    - Logs per-phenotype metrics to wandb (via accelerator.log)
    """

    def __init__(self, name, upsampler_cfg, interpolator_cfg, sampler_cfg, metrics_cfg=None, steps=128, n_samples=None, input_key="data"):
        super().__init__(name, metrics_cfg, n_samples, input_key)
        self.interpolator = instantiate_from_config(interpolator_cfg).cuda()
        self.sampler = SpacedSampler(make_beta_schedule(**sampler_cfg)).cuda()
        self.upsampler = instantiate_from_config(upsampler_cfg).cuda()
        self.steps = steps
        self.name = name
        self.input_key = input_key
        self.n_samples = n_samples


    @torch.no_grad()
    def process_batch(self, model, batch):
        x, phenotypes = batch[self.input_key], batch["phenotypes"]
        if x.dim() == 4:
            downsampled_x = x[:, None, ::2, ...].repeat(1, 3, 1, 1, 1)
        elif x.dim() == 5:
            downsampled_x = x[:, None, ::2, ...].repeat(1, 3, 1, 1, 1, 1) # b, c, s, t, h, w
        downsampled_x = downsampled_x.float()
        downsampled_scaled_x = downsampled_x * 2 - 1

        upsampled_x = self.upsampler.upsample(downsampled_scaled_x, self.sampler, self.interpolator, device="cuda", steps=self.steps, clip_denoised=False, alpha=0.5, scale=1)
        upsampled_x = (upsampled_x + 1) / 2


        upsampled_x = upsampled_x[:, 0, ...]
        pred = model(upsampled_x.float())                   # (B, num_phenotypes)
        return phenotypes.float(), pred

    @torch.no_grad()
    def evaluate(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        model = self.unwrap_model(model)
        # Use the same custom_collate_fn as in training to filter out None / NaN samples
        dataloader = DataLoader(
            dataset,
            batch_size=bs,
            shuffle=False,
            pin_memory=True,
            drop_last=True,
            collate_fn=custom_collate_fn,
        )
        key_prefix = f"{mode}/{self.name}"
        model, test_loader = self.accelerator.prepare(model, dataloader)
        model.eval()

        all_targets = []
        all_preds = []
        all_subjects = []

        sample_ctr = 0
        for _, batch in tqdm(enumerate(test_loader), total=len(test_loader)):
            if self.n_samples is not None and sample_ctr >= self.n_samples:
                break
            # Subject ID can be stored under 'sbj' (most common) or 'subject'
            if "sbj" in batch:
                subject = batch["sbj"]
            elif "subject" in batch:
                subject = batch["subject"]
            else:
                print("Batch must contain 'sbj' or 'subject' for subject identifiers.")
                continue
                

            targets, preds = self.process_batch(model, batch)

            # gather from all devices
            targets = self.accelerator.gather(targets)
            preds = self.accelerator.gather(preds)
            subject = self.accelerator.gather(subject)

            batch_size = preds.size(0)
            for i in range(batch_size):
                if self.n_samples is not None and sample_ctr >= self.n_samples:
                    break
                sample_ctr += 1
                all_targets.append(targets[i].cpu())
                all_preds.append(preds[i].cpu())
                all_subjects.append(subject[i].cpu())

            torch.cuda.empty_cache()

        if len(all_preds) == 0:
            # Nothing evaluated
            return pd.DataFrame(), {}

        targets = torch.stack(all_targets, dim=0)   # (N, P)
        preds = torch.stack(all_preds, dim=0)       # (N, P)
        subjects = torch.stack(all_subjects, dim=0) # (N,)

        num_phenos = targets.shape[1]

        # Try to get phenotype names from the dataset, fall back to generic names
        base_dataset = getattr(dataset, "dataset", dataset)
        phenotype_names = getattr(base_dataset, "phenotypes", None)
        if phenotype_names is None or len(phenotype_names) != num_phenos:
            phenotype_names = [f"pheno_{i}" for i in range(num_phenos)]

        # Build a single DataFrame containing all phenotypes
        data = {"subject": subjects.numpy()}
        for j, name in enumerate(phenotype_names):
            data[f"{name}_target"] = targets[:, j].numpy()
            data[f"{name}_pred"] = preds[:, j].numpy()

        df = pd.DataFrame(data)

        # Compute simple metrics per phenotype (MSE and MAE)
        metrics = {}
        for j, name in enumerate(phenotype_names):
            t = targets[:, j]
            p = preds[:, j]
            mse = torch.mean((p - t) ** 2).item()
            mae = torch.mean(torch.abs(p - t)).item()
            metrics[f"{name}_mse"] = mse
            metrics[f"{name}_mae"] = mae

        # Log per-phenotype metrics to wandb (no images)
        if wandb_log and self.is_main:
            log_dict = {f"{key_prefix}/{k}": v for k, v in metrics.items()}
            self.accelerator.log(log_dict, step=step)

        # Save the full DataFrame with all phenotypes to CSV
        if output_dir is not None and self.is_main:
            os.makedirs(output_dir, exist_ok=True)
            df.to_csv(os.path.join(output_dir, f"{self.name}_results.csv"), index=False)
            print("Saved results to: ", os.path.join(output_dir, f"{self.name}_results.csv"))

        return df, metrics

    def __call__(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True, step=None):
        return self.evaluate(model, dataset, bs, mode, output_dir=output_dir, wandb_log=wandb_log, normalize=normalize, step=step)

