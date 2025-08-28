
import math
from .base import LRScheduler, logger


class CosineAnnealingLR(LRScheduler):
    """Set the learning rate of each parameter group using a cosine annealing schedule.
    
    When last_epoch=-1, sets initial lr as lr. When last_epoch=-1, sets initial lr as lr.
    
    Parameters
    ----------
    T_max: int
        Maximum number of iterations.
        
    eta_min: float
        Minimum learning rate. Default: 0.
        
    last_epoch: int
        The index of last epoch. Default: -1.
        
    verbose: bool
        If ``True``, prints a message to stdout for each update. Default: ``False``.
        
    Notes
    -----
    This class works the same with ``torch.optim.lr_scheduler.CosineAnnealingLR``.
    The only difference that is also why we implement them is that you don't have to pass according optimizers
    into them immediately while initializing them.
    
    Example
    -------
    
    """
    
    def __init__(self, T_max=0, eta_min=0, last_epoch=-1, verbose=False, **kwargs):
        self.T_max = T_max
        self.eta_min = eta_min
        super().__init__(last_epoch, verbose, **kwargs)

    
    def get_lr(self):
        if not self._get_lr_called_within_step:
            logger.warning(
                "⚠️ To get the last learning rate computed by the scheduler, please use `get_last_lr()`.",
            )
        
        if self.last_epoch == 0:
            return [group["lr"] for group in self.optimizer.param_groups]
        elif (self.last_epoch - 1 - self.T_max) % (2 * self.T_max) == 0:
            return [
                group["lr"] + (base_lr - self.eta_min) * (1 - math.cos(math.pi / self.T_max)) / 2
                for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)
            ]
        return [
            (1 + math.cos(math.pi * self.last_epoch / self.T_max)) / 
            (1 + math.cos(math.pi * (self.last_epoch - 1) / self.T_max)) * 
            (group["lr"] - self.eta_min) + self.eta_min
            for group in self.optimizer.param_groups
        ]
    
    def _get_closed_form_lr(self):
        return [
            self.eta_min + (base_lr - self.eta_min) * 
            (1 + math.cos(math.pi * self.last_epoch / self.T_max)) / 2
            for base_lr in self.base_lrs
        ] 