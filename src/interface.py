import time
import os 
import shutil
from pathlib import Path
import traceback
from ema_pytorch import EMA
import wandb
import traceback
import torch
from torchinfo import summary
import gc
from torch.utils.data import DataLoader, Subset
from omegaconf import OmegaConf
import pandas as pd
from abc import ABC, abstractmethod
import nibabel as nib
import numpy as np
from tqdm import tqdm
from matplotlib import pyplot as plt

from .diffusions.gaussian_diffusion import make_beta_schedule
from .utils import Plotter, instantiate_from_config, remove_module_prefix, seed_everything, training_reproducibility_cudnn, interpolate_seg_to_other_view
from .accelerator import AccelerateParent
from .evaluators.base_evaluator import CompositeEvaluator
from .datasets.ukbb import UKBB_NIFTI_cardiac_subject
from .samplers.spaced_sampler import SpacedSampler


class AbstractInterface(ABC):
    def __init__(self, *args, **kwargs):
        pass 

    @abstractmethod
    def train(self):
        pass 

    @abstractmethod
    def test(self):
        pass 

    @abstractmethod
    def infer(self):
        pass

class BaseInterface(AccelerateParent, AbstractInterface):
    def __init__(self, config, mode, ckpt_path=None):
        """
        Initializes the BaseInterface object.

        Args:
            config (dict): The configuration dictionary.
            mode (str): The mode of operation. Must be one of {'train', 'test', 'infer'}.
            ckpt_path (str, optional): The path to the checkpoint file. Defaults to None.

        Raises:
            AssertionError: If the mode is not one of {'train', 'test', 'infer'}.

        Returns:
            None
        """
        # initalize the accelerator singleton
        super().__init__(config.accelerator)
        # Check for correct modes
        assert mode in {'train', 'test', 'infer'}

        # Init arguments
        self.mode = mode
        self.config = config

        # Seed everything to make things reproducible
        seed_everything(self.config.seed + self.rank)
        training_reproducibility_cudnn()

        # Setup logging and output dirs
        self.output_dir = self._init_output_dir()
        self.config.output_dir = self.output_dir

        self.init_dict = self.init_model(ckpt_path=ckpt_path)
        gc.collect()
        torch.cuda.empty_cache()
        self._init_dataset()

        if self.is_main and self.mode == 'train': self.accelerator.init_trackers(
            project_name=self.config.wandb.params.project,
            config=OmegaConf.to_container(self.config, resolve=True),
            init_kwargs={"wandb": {"name": f"{self.config.checkpoint.exp_name}_[{self.init_dict['train_days']}d]"}}
            )

        # if self.is_main and self.mode == 'train': self._init_wandb(self.config, self.init_dict['train_days'])


    @staticmethod
    def _delete_folder(path):
        """
        delete the given path recursively
        """
        try:
            if os.path.isdir(path):
                shutil.rmtree(path)
        except Exception:
            print(traceback.format_exc())

    @staticmethod
    def _create_save_folder(path, config):
        """
        Create a folder at the specified path to save configuration and model files.

        Parameters:
            path (str): The path where the folder should be created.
            config (OmegaConf Config): The configuration to be saved.

        Returns:
            None
        """
        os.makedirs(path, exist_ok = True)
        OmegaConf.save(config, os.path.join(path, "model_config.yaml"))
        os.makedirs(os.path.join(path, "videos"), exist_ok = True)
        os.makedirs(os.path.join(path, "models"), exist_ok = True)

    @staticmethod
    def _init_wandb(config, train_days):
        """
        Initialize the wandb logging for the experiment.

        Parameters:
            config: The configuration object for the experiment.
            train_days: The number of days to train the model.

        Returns:
            None
        """
        wandb.init(
            **config.wandb.params,
            name=f"{config.checkpoint.exp_name}_[{train_days}d]",
            config=OmegaConf.to_container(config, resolve=True) # type: ignore
        )

    def _init_output_dir(self):
        """
        Initializes the output directory based on the configuration settings. 
        Deletes the previous experiment if requested. 
        Creates a save folder and saves the configuration. 
        Returns the output directory path.
        """
        output_dir = Path(os.path.join(self.config.checkpoint.path, self.config.checkpoint.exp_name, self.mode))

        # Delete previous experiment if requested
        if self.config.resume == 'overwrite' and self.is_main:
            self._delete_folder(os.path.join(output_dir, "models"))

        # create save folder and save the config
        if self.is_main and self.mode == "train": self._create_save_folder(output_dir, self.config)

        return output_dir

    def init_model(self, ckpt_path=None):
        self.print(f'Initializing model {self.config.model.target} ...', mode="success")
        model = instantiate_from_config(self.config.model)
        ema_model = EMA(model, **self.config.ema)

        state = {}
        
        if ckpt_path is not None:
            self.print(f"Attempting to load from given checkpoint: {ckpt_path}")
            state = torch.load(ckpt_path, map_location='cpu', mmap=True)
            model.load_state_dict(remove_module_prefix(state['model']), strict=True)
            ema_model.load_state_dict(remove_module_prefix(state['ema_model']))
        else:
            # Handle auto-resume logic
            models_dir = os.path.join(self.output_dir, "models")
            if self.config.resume == 'auto' and self.mode == 'train' and os.path.isdir(models_dir) and len(os.listdir(models_dir)) > 0:
                checkpoints = sorted(os.listdir(os.path.join(self.output_dir, "models")))
                weight_path = os.path.join(self.output_dir, "models", checkpoints[-1])
                self.print(f'Loading Diff-AE checkpoint from: {weight_path}', mode="warning")
                state = torch.load(weight_path, map_location='cpu', mmap=True)

                model.load_state_dict(remove_module_prefix(state['model']))
                try: 
                    ema_model.load_state_dict(remove_module_prefix(state['ema_model']))
                except: 
                    self.print("No ema model found, using model as ema", mode="warning")
                    ema_model = model


        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.print(f"Total parameters in the model: {total_params}", mode="success")
        self.print(f"Total trainable parameters in the model: {trainable_params}", mode="success")


        # Collect state information
        return {
            'ema_model': ema_model,
            'model': model,
            'optimizer': state.get('optimizer', None),
            'scheduler': state.get('scheduler', None),
            'scaler': state.get('scaler', None),
            'train_days': state.get('train_days', 0) + 1,
            'start_time': time.time() - state.get('time_elapsed', 0),
            'steps': state.get('steps', 0),
            'epoch': state.get('epoch', 1)
        }


    def _init_dataset(self):
        """Setting up transforms and dataset.
        """
        assert self.mode in {'train', 'test', 'clf_train', 'clf_test', 'infer'}
        self.print('Initializing dataset...', mode="success")

        ds = instantiate_from_config(self.config.dataset)
        idxs = list(range(0, len(ds)))
        train_idx, eval_idx = int(len(idxs) * self.config.dataset.percentages.train), int(len(idxs) * (self.config.dataset.percentages.eval + self.config.dataset.percentages.train))
        self.train_dataset = Subset(ds, idxs[:train_idx])
        self.eval_dataset = Subset(ds, idxs[train_idx:eval_idx])
        self.test_dataset = Subset(ds, idxs[eval_idx:])

        self.print(f"Train dataset: {len(self.train_dataset)}, Eval dataset: {len(self.eval_dataset)}, Test dataset: {len(self.test_dataset)}", mode="success")
    
    def _init_infer_dataset(self):
        """Full SAX NIfTI stacks of the test subjects, used to upsample whole volumes."""
        base = self.test_dataset.dataset
        subjects = sorted({base.extract_seven_concurrent_numbers(base.fnames[i]) for i in self.test_dataset.indices})
        os.makedirs(self.output_dir, exist_ok=True)
        sbj_file = self.output_dir / "infer_subjects.txt"
        sbj_file.write_text("\n".join(subjects))
        data_path = os.environ.get("CALID_DATA_NIFTI", "./data/ukbb_cmr_nifti")
        dataset = UKBB_NIFTI_cardiac_subject(data_path, sbj_file=str(sbj_file))
        if len(dataset) == 0:
            raise RuntimeError(f"None of the {len(subjects)} test subjects has sa.nii.gz, seg_sa_ED.nii.gz and "
                               f"la_{{2,3,4}}ch.nii.gz in {data_path} (set CALID_DATA_NIFTI).")
        self.print(f"Infer dataset: {len(dataset)} subjects from {data_path}", mode="success")
        return dataset

    def train(self):
        """
        starting the training 
        """
        # add run meta data for resume
        trainer = instantiate_from_config(self.config.trainer, 
                                        self.init_dict,
                                        self.train_dataset,
                                        self.eval_dataset,
                                        output_dir = self.output_dir,
                                        bs = self.config.bs,
                                        num_workers = self.config.num_workers,
                                        )
        
        trainer.train()

    @abstractmethod    
    def test(self):
        pass

    @abstractmethod
    def infer(self):
        pass

class SegmentationInterface(BaseInterface):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def test(self):
        raise NotImplementedError("Please implement test method")
    def infer(self):
        raise NotImplementedError("Please implement infer method")

class CalidInterface(BaseInterface):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def test(self):
        self.print(f"Evaluating on test....", mode="success")
        results_dfs, results_means = CompositeEvaluator()(self.config.test_cfg, self.init_dict["ema_model"].ema_model, self.test_dataset, self.config.bs, "test", output_dir=self.output_dir, wandb_log=False, normalize=self.config.dataset.params.normalize)
        # Fuse the dataframes in results_dfs into a single dataframe
        fused_df = pd.concat(results_dfs.values(), ignore_index=True)
        print("FUSESD: ", fused_df)
        plotter = Plotter(fused_df, self.output_dir)
        plotter.create_all_plots(properties=['num_iter', 'gen_order', 'mask_ratio'], metrics=['MSE'])

    @torch.inference_mode()
    def infer(self):
        test_dataset = self._init_infer_dataset()
        CompositeEvaluator()(self.config.infer_cfg, self.init_dict["model"], test_dataset, self.config.bs, "infer", output_dir=self.output_dir, wandb_log=False, normalize=self.config.dataset.params.normalize)

class BilinearInterface(BaseInterface):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def init_model(self, ckpt_path=None):
        from src.models.models import Bilinear
        params = self.config.model.get("params", OmegaConf.create({}))
        vae_cfg = OmegaConf.to_container(params.vae_cfg, resolve=True) if params.get("vae_cfg") else None
        self.model = Bilinear(vae_cfg=vae_cfg, medaekl_path=params.get("medaekl_path"))

    def test(self):
        self.print(f"Evaluating on test....", mode="success")
        results_dfs, results_means = CompositeEvaluator()(self.config.test_cfg, self.model, self.test_dataset, self.config.bs, "test", output_dir=self.output_dir, wandb_log=False, normalize=True)
        # Fuse the dataframes in results_dfs into a single dataframe
        fused_df = pd.concat(results_dfs.values(), ignore_index=True)
        print("FUSESD: ", fused_df)
        plotter = Plotter(fused_df, self.output_dir)
        plotter.create_all_plots(properties=['num_iter', 'gen_order', 'mask_ratio'], metrics=['MSE'])

    @torch.inference_mode()
    def infer(self):
        test_dataset = self._init_infer_dataset()
        CompositeEvaluator()(self.config.infer_cfg, self.model, test_dataset, self.config.bs, "infer", output_dir=self.output_dir, wandb_log=False, normalize=True)



class AEKLInterface(BaseInterface):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def test(self):
        self.print(f"Evaluating on test....", mode="success")
        results_dfs, results_means = CompositeEvaluator()(self.config.test_cfg, self.init_dict["ema_model"].ema_model, self.test_dataset, self.config.bs, "test", output_dir=self.output_dir, wandb_log=False, normalize=self.config.dataset.params.normalize)
        # Fuse the dataframes in results_dfs into a single dataframe
        fused_df = pd.concat(results_dfs.values(), ignore_index=True)
        print("FUSESD: ", fused_df)

    def infer(self):
        raise NotImplementedError("Please implement infer method")