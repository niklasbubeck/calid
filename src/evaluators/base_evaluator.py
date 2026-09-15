from abc import ABC, abstractmethod
import traceback

from ..utils import *
from ..accelerator import AccelerateParent

class EvaluationTask(ABC, AccelerateParent):
    def __init__(self, *args, **kwargs):
        super().__init__(dict(), **kwargs)
    def save_to_disk(self, *args, **kwargs):
        vid_or_image_to_disk(*args, **kwargs)
        vid_or_image_to_nifti(*args, **kwargs)
    
    def save_to_wandb(self, *args, **kwargs):
        self.log_videos(*args, **kwargs)

    @abstractmethod
    def __call__(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True):
        pass

    @abstractmethod
    def process_batch(self, model, batch):
        pass

    @abstractmethod
    def evaluate(self, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=True):
        pass

class CompositeEvaluator():
    def __call__(self, cfg, model, dataset, bs, mode, output_dir=None, wandb_log=True, normalize=False, step=None):
        tasks = self._get_evaluation_tasks(cfg)

        if len(tasks) == 0:
            print("No tasks to evaluate")
            return None, None
        results_dfs = {}
        results_means = {}
        for task in tasks:
            task_name = task.name
            print(f"Running {task_name}: ")
            df, means = task(model, dataset, bs, mode, output_dir, wandb_log, normalize, step=step)
            print(f"Mean metrics for {task_name}: ", means)
            results_dfs[task_name] = df
            results_means[task_name] = means
        return results_dfs, results_means

    @staticmethod
    def _get_evaluation_tasks(cfg):
        tasks = []
        try: 
            for t in cfg:
                task_cls = instantiate_from_config(t)
                tasks.append(task_cls)
        except Exception as e : 
            print(f"Error loading tasks: {e}")
            print(traceback.format_exc())
        return tasks