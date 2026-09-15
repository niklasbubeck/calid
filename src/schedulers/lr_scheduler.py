import numpy as np
import math

class LambdaWarmUpCosineScheduler():
    """
    note: use with a base_lr of 1.0
    """
    def __init__(self, warm_up_steps, lr_min, lr_max, lr_start, max_decay_steps, verbosity_interval=0):
        self.lr_warm_up_steps = warm_up_steps
        self.lr_start = lr_start
        self.lr_min = lr_min
        self.lr_max = lr_max
        self.lr_max_decay_steps = max_decay_steps
        self.last_lr = 0.
        self.verbosity_interval = verbosity_interval

    def schedule(self, n, **kwargs):
        if self.verbosity_interval > 0:
            if n % self.verbosity_interval == 0: print(f"current step: {n}, recent lr-multiplier: {self.last_lr}")
        if n < self.lr_warm_up_steps:
            lr = (self.lr_max - self.lr_start) / self.lr_warm_up_steps * n + self.lr_start
            self.last_lr = lr
            return lr
        else:
            t = (n - self.lr_warm_up_steps) / (self.lr_max_decay_steps - self.lr_warm_up_steps)
            t = min(t, 1.0)
            lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (
                    1 + np.cos(t * np.pi))
            self.last_lr = lr
            return lr

    def __call__(self, n, *args, **kwargs):
        return self.schedule(n,**kwargs)


class LambdaWarmUpCosineScheduler2():
    """
    supports repeated iterations, configurable via lists
    note: use with a base_lr of 1.0.
    """
    def __init__(self, warm_up_steps, f_min, f_max, f_start, cycle_lengths, verbosity_interval=0, mode="step", num_proc=1, epoch_to_step=None):
        assert len(warm_up_steps) == len(f_min) == len(f_max) == len(f_start) == len(cycle_lengths)
        assert mode=="epoch" and epoch_to_step is not None, f"If you want to use this for epochwise schedule you have to defince the epoch_to_step but is {epoch_to_step}"
        self.lr_warm_up_steps = [steps * num_proc for steps in warm_up_steps]
        self.cycle_lengths = [cycle * num_proc for cycle in cycle_lengths]
        if mode == "epoch": 
            self.lr_warm_up_steps = [steps * epoch_to_step for steps in warm_up_steps]
            self.cycle_lengths = [cycle * epoch_to_step for cycle in cycle_lengths]

        self.f_start = f_start
        self.f_min = f_min
        self.f_max = f_max
        self.cum_cycles = np.cumsum([0] + list(self.cycle_lengths))
        self.last_f = 0.
        self.verbosity_interval = verbosity_interval

    def find_in_interval(self, n):
        interval = 0
        for cl in self.cum_cycles[1:]:
            if n <= cl:
                return interval
            interval += 1

    def schedule(self, n, *args, **kwargs):
        cycle = self.find_in_interval(n)
        n = n - self.cum_cycles[cycle]
        if self.verbosity_interval > 0:
            if n % self.verbosity_interval == 0: print(f"current step: {n}, recent lr-multiplier: {self.last_f}, "
                                                       f"current cycle {cycle}")
        if n < self.lr_warm_up_steps[cycle]:
            f = (self.f_max[cycle] - self.f_start[cycle]) / self.lr_warm_up_steps[cycle] * n + self.f_start[cycle]
            self.last_f = f
            return f
        else:
            t = (n - self.lr_warm_up_steps[cycle]) / (self.cycle_lengths[cycle] - self.lr_warm_up_steps[cycle])
            t = min(t, 1.0)
            f = self.f_min[cycle] + 0.5 * (self.f_max[cycle] - self.f_min[cycle]) * (
                    1 + np.cos(t * np.pi))
            self.last_f = f
            return f

    def __call__(self, n, **kwargs):
        return self.schedule(n, **kwargs)


class LambdaLinearScheduler(LambdaWarmUpCosineScheduler2):

    def schedule(self, n, *args, **kwargs):
        cycle = self.find_in_interval(n)
        n = n - self.cum_cycles[cycle]
        if self.verbosity_interval > 0:
            if n % self.verbosity_interval == 0: print(f"current step: {n}, recent lr-multiplier: {self.last_f}, "
                                                       f"current cycle {cycle}")

        if n < self.lr_warm_up_steps[cycle]:
            f = (self.f_max[cycle] - self.f_start[cycle]) / self.lr_warm_up_steps[cycle] * n + self.f_start[cycle]
            self.last_f = f
            return f
        else:
            f = self.f_min[cycle] + (self.f_max[cycle] - self.f_min[cycle]) * (self.cycle_lengths[cycle] - n) / (self.cycle_lengths[cycle])
            self.last_f = f
            return f
        

class LambdaEpochLinearScheduler:
    def __init__(self, warm_up_epochs, f_min, f_max, f_start, total_epochs, *args, verbosity_interval=0, **kwargs):
        self.warm_up_epochs = warm_up_epochs
        self.f_start = f_start
        self.f_min = f_min
        self.f_max = f_max
        self.total_epochs = total_epochs
        self.last_f = 0.
        self.verbosity_interval = verbosity_interval

    def schedule(self, epoch):
        if self.verbosity_interval > 0:
            if epoch % self.verbosity_interval == 0:
                print(f"current epoch: {epoch}, recent lr-multiplier: {self.last_f}")

        if epoch < self.warm_up_epochs:
            f = (self.f_max - self.f_start) / self.warm_up_epochs * epoch + self.f_start
        else:
            t = (epoch - self.warm_up_epochs) / (self.total_epochs - self.warm_up_epochs)
            t = min(t, 1.0)
            f = self.f_min + 0.5 * (self.f_max - self.f_min) * (1 + np.cos(t * np.pi))

        self.last_f = f
        return f

    def __call__(self, epoch):
        return self.schedule(epoch)