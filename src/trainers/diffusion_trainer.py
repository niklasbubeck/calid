from tqdm import tqdm
import torch
import wandb
import time
import numpy as np
import matplotlib.pyplot as plt 

from matplotlib import pyplot as plt

from ..utils import instantiate_from_config
from .base_trainer import BaseTrainer

class DiffusionTrainer(BaseTrainer):
    def __init__(self, *args, **kwargs):
        """
        Initializes the DiffusionTrainer object.

        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            None

        Initializes the loss weighting, diffusion, evaluator, and training noise tensors. 
        Loads the training meta data and initializes the loss functions.
        """
        super().__init__(*args, **kwargs)
        
        self.loss_weighting = instantiate_from_config(kwargs.get("loss_weighting_cfg", None))
        self.diffusion = instantiate_from_config(kwargs.get("diffusion_cfg", None), loss_weighting=self.loss_weighting)
        self.loss_weighting, self.diffusion = self.prepare(self.loss_weighting, self.diffusion)


    def _log_timestep_loss(self, timestep_loss, timestep_counter):
        timesteps = torch.linspace(0,1,len(timestep_counter))
        timestep_loss = torch.tensor(timestep_loss)
        timestep_counter = torch.tensor(timestep_counter)
    
        fig, ax = plt.subplots()
        ax.plot(timesteps, timestep_loss/timestep_counter)
        ax.set(xlabel='timestep', ylabel=' loss',
            title='Timestep dep loss')
        ax.grid()
        if self.is_main: wandb.log({"TimestepLoss": fig}, commit=False)

    def _log_snr_plots(self, betas, timesteps):
        try: 
            scale_factor = self.model.scale_factor
        except: 
            scale_factor = 1.0
        timesteps = np.linspace(0,timesteps-1,timesteps)
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        snr = (alphas_cumprod*scale_factor)**2/(1-alphas_cumprod)**2
        logsnr = np.log(snr)
        sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = np.sqrt(1. - alphas_cumprod)

        loss_weights = np.array(self.loss_weighting(torch.tensor(timesteps, dtype=torch.int), torch.tensor(alphas_cumprod)))
        fig1, ax = plt.subplots()
        ax.plot(timesteps, sqrt_alphas_cumprod)
        ax.plot(timesteps, sqrt_one_minus_alphas_cumprod)
        ax.set(xlabel='time (t)', ylabel=' signal (alpha), noise(sigma)',
            title='Signal against noise')
        ax.grid()

        fig2, ax = plt.subplots()
        ax.plot(timesteps, logsnr)
        ax.set(xlabel='time (t)', ylabel=' logsnr',
            title='LogSNR against time')
        ax.grid()

        fig3, ax = plt.subplots()
        ax.plot(timesteps, loss_weights)
        ax.set(xlabel='time (t)', ylabel=' loss weighting',
            title='Loss weighting against time')
        ax.grid()
        if self.is_main: wandb.log({"LogSNR": fig2, "SaN": fig1, "Loss Weighting": fig3}, commit=False)

    def train_loop(self, model, ema_model, train_loader, test_loader, optimizer, scheduler):
        return super().train_loop(model, ema_model, train_loader, test_loader, optimizer, scheduler)


class CalidTrainer(DiffusionTrainer):
    def __init__(self, *args, mode="original", **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = mode

    def train_loop(self, model, ema_model, train_loader, test_loader, optimizer, scheduler, scaler):        
        torch.autograd.set_detect_anomaly(False)
        self._log_snr_plots(self.diffusion.betas, self.diffusion.num_timesteps)
        

        self.print('Training start ...', mode="success")
        # mean_reg_variation = torch.tensor(self.mean_reg_variation).to(self.device)
        best_eval = 0
        timestep_loss = [0] * self.diffusion.num_timesteps
        timestep_counter = [1e-5] * self.diffusion.num_timesteps
        for epoch in range(self.n_epochs):
            losses = []
            model.train()
            epoch_start_time = time.time()
            self.print(f'---> Start train epoch {self.epoch}', mode="success")
            pbar = tqdm(train_loader, disable=self.disable_tqdm)
            for self.iter, batch in enumerate(pbar):
                with self.accelerator.accumulate(model):
                    start_time = time.time()
                    optimizer.zero_grad()
                    with torch.amp.autocast('cuda', enabled=False):
                        # get data 
                        sa, slice_cond, text_embed, sbj, slice_nr = batch["sa"], batch["slice_cond"], batch['text_embed'], batch['sbj'], batch['slice_nr']

                        cond = dict(
                            current = sa,
                            slice_cond = slice_cond,
                            prev = slice_cond[:,:,0,...],
                            next = slice_cond[:,:,1,...],
                            text_embed = text_embed,
                        )
                        gt_sa = sa.clone()

                        # model decides itself if its in latent or not 
                        # also model decides how it handles its conditioning 
                        
                        sa = self.unwrap_model(model).vae_encode(sa)
                        cond = self.unwrap_model(model).prepare_condition(cond, mode=self.mode)

                        # prepare time conditioning and diffusion noise
                        t = torch.randint(0, self.diffusion.num_timesteps, (sa.shape[0],), device=self.device)

                        with self.accelerator.autocast():
                            loss_simple, x0_pred = self.diffusion.p_losses(model, sa, t, cond)

                        # track loss per timestep
                        for l, timestep in zip(loss_simple, t):
                            timestep_loss[timestep.item()] += l.mean()
                            timestep_counter[timestep.item()] += 1

                        # let model decide if it uses latent
                        x0_pred = self.unwrap_model(model).vae_decode(x0_pred)
                            
                        loss = self.accelerator.gather(loss_simple).mean()
                        losses.append(loss.item())
                    
                    if scaler is not None:
                        scaler(loss_simple.mean(), optimizer, parameters=model.parameters(), update_grad=True)
                    else:
                        self.accelerator.backward(loss_simple.mean())
                        optimizer.step()
                    ema_model.update()

                # do value logging to wandb   
                log_dict = {
                    'loss': loss.item(),
                    'step': self.steps,
                    'lr': optimizer.param_groups[0]['lr'],
                    'epoch': self.epoch,
                }
                pbar.set_postfix(log_dict)
                if self.is_main: self.accelerator.log(log_dict)
        
                # log images to wandb
                if self.is_main and self.steps % self.log_interval == 0:
                    # log loss per timestep and reset for next cycle
                    self._log_timestep_loss(timestep_loss, timestep_counter)
                    timestep_loss = [0] * self.diffusion.num_timesteps
                    timestep_counter = [1e-5] * self.diffusion.num_timesteps

                self.steps += 1
                scheduler.step()

            # evaluate on eval and train datasets
            if (self.epoch) % self.log_interval == 0:
                self.print(f"Evaluating on EMA....", mode="success")
                self.comp_eval(self.eval_cfg, ema_model.ema_model, self.test_dataset, self.eval_bs, "eval/ema", normalize=self.normalize, output_dir=self.gen_dir, step=None)
                self.print(f"Evaluating on Model....", mode="success")
                self.comp_eval(self.eval_cfg, model, self.test_dataset, self.eval_bs, "eval/model", normalize=self.normalize, output_dir=self.gen_dir, step=None)

                
            # Saving a checkpoint
            if self.is_main and (self.epoch) % self.save_interval == 0:
                additional_data = {
                    "steps": self.steps,
                    "time_elapsed": time.time() - self.start_time,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                }
                self.save_ckpt(name=f'ckpt.{self.train_days}.pt', **additional_data)
            epoch_elapsed_time = time.time() - epoch_start_time
            self.print(f'Epoch {self.epoch} done. ({epoch_elapsed_time:.1f} sec)', mode="success")
            self.epoch += 1

        self.print('Training done', mode="success")
        return best_eval


