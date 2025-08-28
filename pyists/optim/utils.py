"""

"""
from pyists.optim import Adam, SGD, RMSprop, Adadelta, Adagrad, AdamW
from pyists.optim.lr_scheduler import (LambdaLR, MultiplicativeLR, StepLR, MultiStepLR, ConstantLR, ExponentialLR, \
                                       LinearLR, CosineAnnealingLR, WarmupCosineAnnealingLR)




def get_optimizer(optimizer_name, lr=0.001, **kwargs):
    """
    Get optimizer by name and model parameters.
    :param optimizer_name: optimizer name, such as 'adam', 'sgd', 'rmsprop'
    :param model_params: model parameters
    :param lr: learning rate
    :param kwargs: other parameters for optimizer
    :return: optimizer
    """
    assert optimizer_name.lower() in ['adam', 'sgd', 'rmsprop', 'adadelta', 'adagrad',
                              'adamw'], 'Unsupported optimizer: {}'.format(optimizer_name)
    if optimizer_name.lower() == 'adam':
        return Adam(lr=lr, **kwargs)
    elif optimizer_name.lower() == 'sgd':
        return SGD(lr=lr, **kwargs)
    elif optimizer_name.lower() == 'rmsprop':
        return RMSprop(lr=lr, **kwargs)
    elif optimizer_name.lower() == 'adadelta':
        return Adadelta(lr=lr, **kwargs)
    elif optimizer_name.lower() == 'adagrad':
        return Adagrad(lr=lr, **kwargs)
    elif optimizer_name.lower() == 'adamw':
        return AdamW(lr=lr, **kwargs)
    else:
        raise ValueError('Unsupported optimizer: {}'.format(optimizer_name))


def get_scheduler(scheduler_name, **kwargs):
    """
    Get learning rate scheduler by name and optimizer.
    :param optimizer: optimizer
    :param scheduler_name: scheduler name, such as 'cosine', 'exponential', 'plateau', 'step'
    :param kwargs: other parameters for scheduler
    :return: scheduler
    """
    assert scheduler_name.lower() in ['exponential', 'step', 'linear', 'lambda', 'constant', 'multistep',
                              'multiplicative', 'cosine', 'warmup_cosine', 'none'], 'Unsupported scheduler: {}'.format(scheduler_name)
    if scheduler_name.lower() == 'multistep':
        scheduler = MultiStepLR(**kwargs)
    elif scheduler_name.lower() == 'exponential':
        scheduler = ExponentialLR(**kwargs)
    elif scheduler_name.lower() == 'constant':
        scheduler = ConstantLR(**kwargs)
    elif scheduler_name.lower() == 'step':
        scheduler = StepLR(**kwargs)
    elif scheduler_name.lower() == 'linear':
        scheduler = LinearLR(**kwargs)
    elif scheduler_name.lower() == 'lambda':
        scheduler = LambdaLR(**kwargs)
    elif scheduler_name.lower() == 'multiplicative':
        scheduler = MultiplicativeLR(**kwargs)
    elif scheduler_name.lower() == 'cosine':
        scheduler = CosineAnnealingLR(**kwargs)
    elif scheduler_name.lower() == 'warmup_cosine':
        scheduler = WarmupCosineAnnealingLR(**kwargs)
    else:
        scheduler = None
    return scheduler
