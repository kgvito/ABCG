import numpy as np
import torch
from sklearn.utils import compute_class_weight


def get_class_weight(y, args):
    assert args is not None, "args should not be None"
    assert y is not None, "y should not be None"
    assert hasattr(args, "class_weight"), "class_weight should be an attribute of args"
    if args.class_weight:
        class_weight = compute_class_weight("balanced",
                                            classes=np.arange(len(np.unique(y))),
                                            y=y)
        class_weight = torch.FloatTensor(class_weight).to(args.device)
    else:
        class_weight = None
    return class_weight
