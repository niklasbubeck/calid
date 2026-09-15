from pathlib import Path
import os
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
import wandb
from einops import rearrange
import time
from functools import partial
import traceback
import numpy as np
import matplotlib.pyplot as plt 
import random as rand
import math
from torchinfo import summary
import gc
from abc import abstractmethod, ABC
from torch.utils.data.dataloader import default_collate

import torch.nn.functional as F
from monai.networks.utils import one_hot
from generative.losses import PatchAdversarialLoss, PerceptualLoss
from generative.networks.nets import AutoencoderKL, PatchDiscriminator
from monai.networks.layers import Act
from ema_pytorch import EMA
from matplotlib import pyplot as plt
from torch.nn import L1Loss
from torch.optim.lr_scheduler import LambdaLR
import random
import timeit
from torch.profiler import profile, record_function, ProfilerActivity

from ..scalers.scalers import NativeScalerWithGradNormCount
from ..utils import instantiate_from_config, Meter, seed_everything, training_reproducibility_cudnn, vid_or_image_to_disk, delay2str
from ..accelerator import AccelerateParent, find_executable_batch_size
from ..evaluators.base_evaluator import CompositeEvaluator


def custom_collate_fn(batch):
    """Filter out None and entries where any value is NaN from the batch."""
    def has_nan(item):
        if item is None:
            return True
        # If item is a dict (most dataloader cases), check any value for NaN tensor
        if isinstance(item, dict):
            for v in item.values():
                if isinstance(v, torch.Tensor):
                    if torch.isnan(v).any():
                        return True
                elif isinstance(v, float) or isinstance(v, int):
                    if isinstance(v, float) and math.isnan(v):
                        return True
                elif isinstance(v, np.ndarray):
                    if np.isnan(v).any():
                        return True
                # Can add more types if necessary
        # If item is a tensor directly
        elif isinstance(item, torch.Tensor):
            if torch.isnan(item).any():
                return True
        elif isinstance(item, float):
            if math.isnan(item):
                return True
        elif isinstance(item, np.ndarray):
            if np.isnan(item).any():
                return True
        return False

    filtered_batch = [item for item in batch if item is not None and not has_nan(item)]
    if not filtered_batch:
        return {}
    # Assume each item is a dict. Merge items by collating each key across the filtered batch
    keys = filtered_batch[0].keys()
    collated = {}
    for key in keys:
        values = [d[key] for d in filtered_batch]
        collated[key] = default_collate(values)
    return collated

class BaseTrainer(AccelerateParent, ABC):
    def __init__(self, model_info: dict, train_dataset, test_dataset, optimizer_cfg, scheduler_cfg, earlystop_cfg, evaluation_cfg, scaler_cfg=None, bs=256, eval_bs=16, num_workers=4, n_epochs=4000, log_interval=50, save_interval=1, output_dir="outputs", reduction_strategy="exponential", normalize=False, input_key="data", **kwargs):        
        # Unpack model information from the dictionary
        self.model = model_info['model']
        self.ema_model = model_info['ema_model']
        self.optim_states = model_info['optimizer']
        self.schedule_states = model_info['scheduler']
        self.scaler_states = model_info['scaler']
        # Get run metadata from the dictionary
        self.start_time = model_info['start_time']
        self.train_days = model_info['train_days']
        self.steps = model_info['steps']
        self.epoch = model_info['epoch']
        self.normalize = normalize
        self.epoch_to_steps=None
        self.input_key = input_key
        self.optimizer_cfg = optimizer_cfg
        self.scheduler_cfg = scheduler_cfg
        self.scaler_cfg = scaler_cfg

        self.output_dir = output_dir
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset

        self.bs = bs
        self.eval_bs = eval_bs
        self.num_workers = num_workers
        self.reduction_strategy = reduction_strategy

        # Initialize EarlyStopper
        self.early_stopper = instantiate_from_config(earlystop_cfg)

        self.comp_eval = CompositeEvaluator()
        self.eval_cfg = evaluation_cfg

        # init checkpoints triggers
        self.n_epochs = n_epochs - self.epoch
        self.ckpt_dir = os.path.join(self.output_dir, 'models')
        self.gen_dir = os.path.join(self.output_dir, "media")
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.print(f'Output a log for every {self.log_interval} steps', mode="warning")
        self.print(f'Save checkpoint every {self.save_interval} steps', mode="warning")
        self.print(f'Checkpoints are saved in {self.ckpt_dir}', mode="warning")

        # Free memory
        del model_info

        # Assertions
        assert not (self.accelerator.mixed_precision in ['fp16', 'bf16'] and scaler_cfg is not None), f"Custom scalers don't work for mixed precision! You have {self.accelerator.mixed_precision} and want to use {scaler_cfg.target}"

    def get_optimizer(self, named_params, batch_size, optim_state=None):
        """
        A function to get the optimizer for the model.

        :param params: (optional) The parameters to optimize. Defaults to None.
        :return: The optimizer for the model.
        """
        assert 'target' in self.optimizer_cfg, "Missing 'target' in optimizer config"

        # Initialize Effectives
        effective_batch_size = batch_size * self.num_processes * self.accelerator.gradient_accumulation_steps


        if self.optimizer_cfg.scale_lr:
            base_lr = self.optimizer_cfg.params.lr
            self.optimizer_cfg.params.lr = effective_batch_size * base_lr / self.optimizer_cfg.scale # magic number from MARs -> https://github.com/LTH14/mar/blob/3f077f07d86a3a384555a700deede4a4887b25d6/main_mar.py
            self.print(
                "USING LR SCALING: \n Setting learning rate to {:.2e} = {} (accum_steps)  {} (num_gpus) * {} (batchsize) * {:.2e} (base_lr) / {:.2e}".format(
                    self.optimizer_cfg.params.lr, self.accelerator.gradient_accumulation_steps, self.num_processes, batch_size, base_lr, self.optimizer_cfg.scale), mode="warning")
        else:
            self.print(f"NOT USING LR SCALING: \n Setting learning rate to {self.optimizer_cfg.params.lr:.2e}", mode="warning")
        params = dict(named_params).values()
        optimizer = instantiate_from_config(self.optimizer_cfg, params=params)
        if optim_state is not None:
            optimizer.load_state_dict(optim_state)
        
        return optimizer
    
    def get_scheduler(self, optimizer, total_steps, scheduler_cfg, schedule_state=None):
        """
        Retrieve the scheduler based on the specified optimizer and scheduler name.

        :param optimizer: The optimizer for which to retrieve the scheduler.
        :return: The scheduler for the specified optimizer.
        """
        assert 'target' in scheduler_cfg, "Missing 'target' in scheduler config"
        if "torch" in scheduler_cfg.target:
            if scheduler_cfg.params.total_iters is not None:
                self.print(f"Using total_iters: {total_steps}", mode="warning")
                scheduler_cfg.params.total_iters = total_steps
                scheduler = instantiate_from_config(scheduler_cfg, optimizer=optimizer, last_epoch=self.epoch if self.epoch > 0 else -1)
            else: 
                scheduler = instantiate_from_config(scheduler_cfg, optimizer=optimizer, last_epoch=self.epoch if self.epoch > 0 else -1)

        else:
            # give it a custom learning rate schedule as a Lambda function loaded from diffae.schedulers
            schedule = instantiate_from_config(scheduler_cfg, num_proc=self.num_processes, epoch_to_step=self.epoch_to_steps)
            scheduler = LambdaLR(optimizer, lr_lambda=schedule.schedule, last_epoch=self.epoch if self.epoch > 1 else -1)
        
        if schedule_state is not None:
            scheduler.load_state_dict(schedule_state)
        
        return scheduler           

    def get_scaler(self, scaler_cfg, scaler_state=None):
        scaler = instantiate_from_config(scaler_cfg)
        if scaler_state is not None:
            scaler.load_state_dict(scaler_state)
        return scaler

    @abstractmethod
    def train_loop(self, model, ema_model, train_loader, test_loader, optimizer, scheduler, scaler):
        pass

    def train(self):

        # TODO: Currently not working reliably for multi-gpu setting when resuming and the main process needs more vram causing only the main process to fail. 
        @find_executable_batch_size(starting_batch_size=self.bs, reduction_strategy=self.reduction_strategy)
        def inner_train(batch_size):
            self.print(f"You are training with adaptive batch size: {batch_size}", mode="warning")
            self.effective_batch_size = batch_size * self.num_processes * self.accelerator.gradient_accumulation_steps

            train_loader = DataLoader(self.train_dataset, batch_size=batch_size, num_workers=self.num_workers, shuffle=True, pin_memory=True, drop_last=True, persistent_workers=True, collate_fn=custom_collate_fn)
            test_loader = DataLoader(self.test_dataset, batch_size=batch_size, num_workers=self.num_workers, shuffle=False, pin_memory=True, drop_last=True, persistent_workers=True, collate_fn=custom_collate_fn)

            self.epoch_to_steps = len(train_loader)

            # init optimizer and scheduler
            named_params = self.model.named_parameters() 
            optimizer = self.get_optimizer(named_params, batch_size, self.optim_states)

            total_steps = self.n_epochs * len(train_loader)
            scheduler = self.get_scheduler(optimizer, total_steps, self.scheduler_cfg, self.schedule_states)

            scaler = self.get_scaler(self.scaler_cfg, self.scaler_states) if self.scaler_cfg is not None else None

            model, ema_model, train_loader, test_loader, optimizer, scheduler, scaler = self.prepare(self.model, self.ema_model, train_loader, test_loader, optimizer, scheduler, scaler)
            self.train_loop(model, ema_model, train_loader, test_loader, optimizer, scheduler, scaler)

        inner_train()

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
            ema_model = self.ema_model.state_dict(),
            model = self.model.state_dict(),
            **kwargs
        )

        # os.makedirs(path, exist_ok=True)
        torch.save(state, path)
        self.print(f"Saving checkpoint to {path} ...", mode="success")

