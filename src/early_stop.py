from accelerate import Accelerator
from abc import ABC, abstractmethod

class EarlyStopBase(ABC):
    @abstractmethod
    def check_early_stopping(self, current_loss):
        pass

class EarlyStoppingCallback(EarlyStopBase):
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')

    def check_early_stopping(self, current_loss):
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience