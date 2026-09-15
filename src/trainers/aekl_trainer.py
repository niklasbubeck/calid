from tqdm import tqdm
import torch
import wandb
import time
import torch.nn.functional as F
import os
from generative.losses import PatchAdversarialLoss, PerceptualLoss
from generative.networks.nets import AutoencoderKL, PatchDiscriminator
from torch.nn import L1Loss
from ..utils import instantiate_from_config
from torch.utils.data import DataLoader
from ..evaluators.base_evaluator import CompositeEvaluator

from ..accelerator import AccelerateParent


class AEKLTrainer(AccelerateParent):
    def __init__(self, model_info: dict, train_dataset, test_dataset, discriminator_cfg, perceptual_cfg, adversarial_cfg, optimizer_g_cfg, optimizer_d_cfg, weights_cfg, evaluation_cfg=None, bs=256, eval_bs=4, num_workers=4, n_epochs=4000, log_interval=50, save_interval=1, output_dir="outputs", **kwargs):
        """
        Initializes an instance of the AEKLTrainer class.

        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Initializes the following attributes:
            - discriminator: An instance of the PatchDiscriminator class with the specified parameters.
            - perceptual_loss: An instance of the PerceptualLoss class with the specified parameters.
            - steps: An integer representing the number of steps taken.
            - optimizer_g: An instance of the Adam optimizer for the model parameters.
            - optimizer_d: An instance of the Adam optimizer for the discriminator parameters.
            - kl_weight: A float representing the weight for the KL loss.
            - l1_loss: An instance of the L1Loss class.
            - adv_loss: An instance of the PatchAdversarialLoss class with the specified parameters.
            - adv_weight: A float representing the weight for the adversarial loss.
            - perceptual_weight: A float representing the weight for the perceptual loss.

        Returns:
            None
        """

        self.model = model_info['model']
        self.start_time = model_info['start_time']
        self.train_days = model_info['train_days']
        self.steps = model_info['steps']
        self.epoch = model_info['epoch']
        self.n_epochs = n_epochs
        self.log_interval = log_interval
        self.save_interval = save_interval

        self.test_dataset = test_dataset
        self.train_dataset = train_dataset


        self.train_loader = DataLoader(train_dataset, batch_size=bs, num_workers=num_workers, shuffle=True, pin_memory=True, drop_last=True, persistent_workers=True)
        self.test_loader = DataLoader(test_dataset, batch_size=eval_bs, num_workers=num_workers, shuffle=False, pin_memory=True, drop_last=True, persistent_workers=True)

        self.comp_eval = CompositeEvaluator()
        self.eval_cfg = evaluation_cfg
        self.discriminator = instantiate_from_config(discriminator_cfg)
        self.discriminator = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.discriminator)
        self.perceptual_loss = instantiate_from_config(perceptual_cfg)

        self.steps = 0
        self.optimizer_g = instantiate_from_config(optimizer_g_cfg ,params=self.model.parameters())
        self.optimizer_d = instantiate_from_config(optimizer_d_cfg ,params=self.discriminator.parameters())

        self.kl_weight = weights_cfg.get("kl_weight", 1e-6)
        self.l1_loss = L1Loss()
        self.adv_loss = instantiate_from_config(adversarial_cfg)
        self.adv_weight = weights_cfg.get("adv_weight", 0.01)
        self.perceptual_weight = weights_cfg.get("perceptual_weight", 0.001)

        self.output_dir = output_dir
        self.ckpt_dir = os.path.join(self.output_dir, 'models')
        self.gen_dir = os.path.join(self.output_dir, "media")

        # prepare the model, optimizer, and loss functions
        self.model, self.train_loader, self.test_loader, self.optimizer_g, self.optimizer_d, self.adv_loss, self.perceptual_loss, self.discriminator = self.prepare(self.model, self.train_loader, self.test_loader, self.optimizer_g, self.optimizer_d, self.adv_loss, self.perceptual_loss, self.discriminator)


    def train(self):        
        """
        Train the model using the specified parameters.

        Parameters:
            unet_number (int): The number associated with the UNet model.

        Returns:
            None
        """
        
        torch.autograd.set_detect_anomaly(True)
        
        
        self.print('Training start ...', mode="success")

        for epoch in range(self.n_epochs):
            self.model.train()
            self.epoch_start_time = time.time()
            self.print(f'---> Start train epoch {self.epoch}', mode="success")
            pbar = tqdm(self.train_loader, disable=self.disable_tqdm)
            for self.iter, batch in enumerate(pbar):
                self.model.train()
                start_time = time.time()
                self.optimizer_g.zero_grad(set_to_none=True)
                # get data 
                sa = batch["sa"]
                # sa = F.interpolate(sa, size=(32, 64, 64), mode='trilinear')
                reconstruction, z_mu, z_sigma  = self.model(sa)

                recons_loss = self.l1_loss(reconstruction.float(), sa.float())

                kl_loss = 0.5 * torch.sum(z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2)) - 1, dim=[1, 2, 3])
                kl_loss = torch.sum(kl_loss) / kl_loss.shape[0]

                logits_fake = self.discriminator(reconstruction.contiguous().float())[-1]
                p_loss = self.perceptual_loss(reconstruction.float(), sa.float())
                generator_loss = self.adv_loss(logits_fake, target_is_real=True, for_discriminator=False)
                loss_g = recons_loss + self.kl_weight * kl_loss + self.perceptual_weight * p_loss + self.adv_weight * generator_loss

                loss_g.backward()
                self.optimizer_g.step()

                # Discriminator part
                self.optimizer_d.zero_grad(set_to_none=True)

                logits_fake = self.discriminator(reconstruction.contiguous().detach())[-1]
                loss_d_fake = self.adv_loss(logits_fake, target_is_real=False, for_discriminator=True)
                logits_real = self.discriminator(sa.contiguous().detach())[-1]
                loss_d_real = self.adv_loss(logits_real, target_is_real=True, for_discriminator=True)
                discriminator_loss = (loss_d_fake + loss_d_real) * 0.5

                loss_d = self.adv_weight * discriminator_loss

                loss_d.backward()
                self.optimizer_d.step()

                # do value logging to wandb   
                pbar.set_postfix({
                    'recons_loss': f'{recons_loss:4g}',
                    'gen_loss': f'{generator_loss:4g}',
                    'disc_loss': f'{discriminator_loss:4g}',
                    'step': f'{self.steps:4g}',
                })
                
        
                if self.is_main: wandb.log({"train/recons_loss": recons_loss, "train/gen_loss": generator_loss, "train/disc_loss": discriminator_loss, "optimizer_d":self.optimizer_d.param_groups[0]['lr'], "optimizer_g":self.optimizer_g.param_groups[0]['lr']})

                self.steps += 1
                # evaluate on eval and train datasets
            if (self.steps) % self.log_interval == 0 and len(self.test_loader) > 0:
                self.model.eval()
                with torch.no_grad():
                    psnr_list = []
                    mse_list = []
                    for batch in self.test_loader:
                        sa = batch["sa"]
                        reconstruction, z_mu, z_sigma  = self.model(sa)
                        
                        mse = torch.mean((reconstruction - sa) ** 2)
                        psnr = 10 * torch.log10(1 / mse)
                        psnr_list.append(psnr)
                        mse_list.append(mse)

                    psnr_list = torch.stack(psnr_list)
                    mse_list = torch.stack(mse_list)

                    self.print(f"PSNR: {psnr_list.mean():.4f} ± {psnr_list.std():.4f}", mode="success")
                    self.print(f"MSE: {mse_list.mean():.4f} ± {mse_list.std():.4f}", mode="success")
                    
                    wandb.log({"eval/psnr": psnr_list.mean(), "eval/mse": mse_list.mean()})
                    concatenated = torch.cat((sa, reconstruction), dim=-2) / 2 + 0.5
                    self.log_videos(concatenated, f"eval/reconstruction")
                        


            # save checkpoint
            if self.is_main:
                if (self.epoch) % self.save_interval == 0:
                    additional_data = {
                        "steps": self.steps,
                        "time_elapsed": time.time() - self.start_time,
                    }
                    self.save_ckpt(name=f'ckpt.{self.train_days}.pt', **additional_data)

                
            epoch_elapsed_time = time.time() - self.epoch_start_time
            self.print(f'Epoch {self.epoch} done. ({epoch_elapsed_time:.1f} sec)', mode="success")
            self.epoch += 1 

        self.print('Training done', mode="success")

    def save_ckpt(self, name, **kwargs):
        """
        Save the current model checkpoint to a file.

        :param name: str - The name of the checkpoint file.
        :param **kwargs: Additional keyword arguments to include in the checkpoint state.
        :return: None
        """
        path = os.path.join(self.ckpt_dir, name)
        state = dict(
            epoch = self.epoch,
            train_days = self.train_days,
            model = self.model.state_dict(),
            **kwargs
        )

        # os.makedirs(path, exist_ok=True)
        torch.save(state, path)
        self.print(f"Saving checkpoint to {path} ...", mode="success")