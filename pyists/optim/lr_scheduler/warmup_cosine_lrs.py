
import math
from .base import LRScheduler, logger


class WarmupCosineAnnealingLR(LRScheduler):
    """Set the learning rate of each parameter group using a cosine annealing schedule with warmup.
    
    First performs a linear warmup for warmup_epochs, then follows a cosine annealing schedule.
    
    Parameters
    ----------
    warmup_epochs: int
        Number of epochs for the linear warmup.
    
    T_max: int
        Maximum number of iterations.
    
    eta_min: float
        Minimum learning rate after cosine annealing. Default: 0.
    
    warmup_start_lr: float
        Initial learning rate for warmup. Default: 0.
    
    last_epoch: int
        The index of last epoch. Default: -1.
    
    verbose: bool
        If ``True``, prints a message to stdout for each update. Default: ``False``.
    
    Notes
    -----
    During the warmup phase, the learning rate increases linearly from warmup_start_lr to the base_lr.
    After warmup, the learning rate follows a cosine annealing schedule.
    
    Example
    -------
    
    """
    def __init__(self, warmup_epochs=10, T_max=40, eta_min=1e-5, warmup_start_lr=1e-5, last_epoch=-1, verbose=False, **kwargs):
        super().__init__(last_epoch, verbose, **kwargs)
        self.warmup_epochs = warmup_epochs
        self.T_max = T_max
        self.eta_min = eta_min
        self.warmup_start_lr = warmup_start_lr

    
    def get_lr(self):
        if not self._get_lr_called_within_step:
            logger.warning(
                "⚠️ To get the last learning rate computed by the scheduler, please use `get_last_lr()`.",
            )
        
        # Initial stage, return current learning rate
        if self.last_epoch == 0:
            return [
                self.warmup_start_lr if self.warmup_start_lr is not None and self.warmup_epochs > 0 
                else group["lr"] for group in self.optimizer.param_groups
            ]
        
        # Warmup stage, linearly increase learning rate
        if self.last_epoch <= self.warmup_epochs:
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * 
                (self.last_epoch / self.warmup_epochs) 
                for base_lr in self.base_lrs
            ]
        
        # Cosine annealing stage
        adjusted_epoch = self.last_epoch - self.warmup_epochs
        adjusted_T_max = self.T_max - self.warmup_epochs
        
        # Avoid division by zero error
        if adjusted_T_max <= 0:
            return [self.eta_min for _ in self.base_lrs]
        
        # Calculate learning rate using cosine annealing formula
        return [
            self.eta_min + (base_lr - self.eta_min) * 
            (1 + math.cos(math.pi * adjusted_epoch / adjusted_T_max)) / 2
            for base_lr in self.base_lrs
        ]
    
    def _get_closed_form_lr(self):
        # 初始阶段
        if self.last_epoch == 0:
            return [
                self.warmup_start_lr if self.warmup_start_lr is not None and self.warmup_epochs > 0 
                else base_lr for base_lr in self.base_lrs
            ]
        
        # Warmup阶段
        if self.last_epoch <= self.warmup_epochs:
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * 
                (self.last_epoch / self.warmup_epochs) 
                for base_lr in self.base_lrs
            ]
        
        # Cosine annealing stage
        adjusted_epoch = self.last_epoch - self.warmup_epochs
        adjusted_T_max = self.T_max - self.warmup_epochs
        
        if adjusted_T_max <= 0:
            return [self.eta_min for _ in self.base_lrs]
        
        return [
            self.eta_min + (base_lr - self.eta_min) * 
            (1 + math.cos(math.pi * adjusted_epoch / adjusted_T_max)) / 2
            for base_lr in self.base_lrs
        ] 