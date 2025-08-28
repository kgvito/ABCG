from pyists.optim.utils import get_scheduler


def choose_scheduler(args, **kwargs):
    if args.scheduler == 'warmup_cosine':
        lr_scheduler=get_scheduler(args.scheduler, warmup_epochs=kwargs['warmup_epochs'] if 'warmup_epochs' in kwargs else 10, T_max=kwargs['T_max'] if 'T_max' in kwargs else args.epochs-10)
    elif args.scheduler == 'linear':
        lr_scheduler=get_scheduler(args.scheduler, factor=kwargs['factor'] if 'factor' in kwargs else 1.0/3)
    elif args.scheduler == 'step':
        lr_scheduler=get_scheduler(args.scheduler, step_size=kwargs['step_size'] if 'step_size' in kwargs else 10, gamma=0.1)
    elif args.scheduler == 'exponential':
        lr_scheduler=get_scheduler(args.scheduler, gamma=kwargs['gamma'] if 'gamma' in kwargs else 0.1)
    elif args.scheduler == 'multistep':
        lr_scheduler=get_scheduler(args.scheduler, milestones=kwargs['milestones'] if 'milestones' in kwargs else [10, 20, 30], gamma=kwargs['gamma'] if 'gamma' in kwargs else 0.1)
    elif args.scheduler == 'lambda':
        lr_scheduler=get_scheduler(args.scheduler, lr_lambda=kwargs['lr_lambda'] if 'lr_lambda' in kwargs else [10, 20, 30], gamma=kwargs['gamma'] if 'gamma' in kwargs else 0.1)
    elif args.scheduler == 'multiplicative':
        lr_scheduler=get_scheduler(args.scheduler, lr_lambda=kwargs['lr_lambda'] if 'lr_lambda' in kwargs else 0.1)
    elif args.scheduler == 'cosine':
        lr_scheduler=get_scheduler(args.scheduler, T_max=kwargs['T_max'] if 'T_max' in kwargs else args.epochs)
    elif args.scheduler == 'none':
        lr_scheduler = get_scheduler(args.scheduler)
    else:
        raise ValueError(f"Unknown scheduler: {args.scheduler}")
    return lr_scheduler


