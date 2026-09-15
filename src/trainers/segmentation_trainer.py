from tqdm import tqdm
import torch
import wandb
import time

import torch.nn.functional as F
from monai.networks.utils import one_hot


from ..utils import instantiate_from_config
from .base_trainer import BaseTrainer
from ..losses.loss import SegmentationCriterion


class SegmentationTrainer(BaseTrainer):
    def __init__(self, *args, **kwargs):
        """
        Initializes the SegmentationTrainer object.

        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            None

        Initializes the criterion_seg attribute by calling the get_loss_seg method.
        """
        super().__init__(*args, **kwargs)
        self.criterion_seg = SegmentationCriterion(include_background=False, type="dice")

    def train_loop(self, model, ema_model, train_loader, test_loader, optimizer, scheduler, scaler): 
        """
        Trains the model for a specified number of epochs.

        Args:
            unet_number (int): The number of the U-Net model. Defaults to 0.

        Returns:
            None
        """

        self.print('Training start ...', mode="success")
        for epoch in range(self.n_epochs):
            self.model.train()
            self.epoch_start_time = time.time()
            self.print(f'---> Start train epoch {self.epoch}', mode="success")
            pbar = tqdm(train_loader, disable=self.disable_tqdm)
            for self.iter, batch in enumerate(pbar):
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=False):
                    # get data 
                    sa, sa_seg  = batch["sa"],batch['sa_seg']

                    gt_sa = (sa.clone() + 1)*2

                    with self.accelerator.autocast():
                        out_seg = self.model(sa) 
                        out_seg = F.softmax(out_seg, dim=1)
                        
                    # log images to wandb
                    if self.is_main and self.steps % 1000 == 0:
                        vid_seg = torch.cat([gt_sa[:,0,...].unsqueeze(1), sa_seg, torch.argmax(out_seg, dim=1).unsqueeze(1)], dim=-2)
                        self.log_videos(vid_seg/4, "train_seg", normalize=False)
                    
                    loss, dice_seg = self.criterion_seg(out_seg, one_hot(sa_seg, num_classes=4), one_hot_enc=False)
                    
                    loss = loss.mean()

                
                if scaler is not None:
                    scaler(loss, optimizer, parameters=model.parameters(), update_grad=True)
                else:
                    self.accelerator.backward(loss)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                ema_model.update()
        

                 # do value logging to wandb   
                log_dict = {
                    'loss': f'{loss:4g}',
                    'step': f'{self.steps:4g}',
                    'lr': optimizer.param_groups[0]['lr'],
                    'epoch': self.epoch
                }
                pbar.set_postfix(log_dict)
                if self.is_main: self.accelerator.log(log_dict)

                self.steps += 1
                scheduler.step()


                # evaluate on eval and train datasets
            if (self.epoch) % self.log_interval == 0:
                self.print(f"Evaluating on EMA....", mode="success")
                self.comp_eval(self.eval_cfg, model, self.train_dataset, self.eval_bs, "train/model", normalize=self.normalize, output_dir=self.gen_dir, step=None)
                self.print(f"Evaluating on Model....", mode="success")
                self.comp_eval(self.eval_cfg, model, self.test_dataset, self.eval_bs, "eval/model", normalize=self.normalize, output_dir=self.gen_dir, step=None)

                
            # save checkpoint
            if self.is_main:
                if (self.epoch) % self.save_interval == 0:
                    additional_data = {
                    "steps": self.steps,
                    "time_elapsed": time.time() - self.start_time,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                }
                    self.save_ckpt(name=f'ckpt.{self.train_days}.pt', **additional_data)

                
            epoch_elapsed_time = time.time() - self.epoch_start_time
            self.print(f'Epoch {self.epoch} done. ({epoch_elapsed_time:.1f} sec)', mode="success")
            self.epoch += 1

        self.print('Training done', mode="success")