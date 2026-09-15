from .base_trainer import BaseTrainer
import torch 
import time
from tqdm import tqdm

class RegressionTrainer(BaseTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def train_loop(self, model, ema_model, train_loader, test_loader, optimizer, scheduler, scaler):        
        torch.autograd.set_detect_anomaly(False)
        

        self.print('Training start ...', mode="success")
        # mean_reg_variation = torch.tensor(self.mean_reg_variation).to(self.device)
        best_eval = 0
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
                        sa, phenotypes = batch[self.input_key], batch["phenotypes"]


                        with self.accelerator.autocast():
                            pred = model(sa.float())
                            loss_simple = torch.nn.functional.l1_loss(pred, phenotypes.float(), reduction='mean')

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

                self.steps += 1
                scheduler.step()

            # evaluate on eval and train datasets
            if (self.epoch) % self.log_interval == 0:
                self.print(f"Evaluating on Eval....", mode="success")
                self.comp_eval(self.eval_cfg, model, self.test_dataset, self.eval_bs, "eval/model", normalize=self.normalize, output_dir=self.gen_dir, step=None)
                self.print(f"Evaluating on Train....", mode="success")
                self.comp_eval(self.eval_cfg, model, self.train_dataset, self.eval_bs, "train/model", normalize=self.normalize, output_dir=self.gen_dir, step=None)
                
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