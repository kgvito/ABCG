
import torch
import random
import numpy as np
from .logging import logger

RANDOM_SEED = 42


def set_random_seed(random_seed: int = RANDOM_SEED) -> None:
    """Manually set the random state to make PyISTS output reproducible results.

    Parameters
    ----------
    random_seed :
        The seed to be set for generating random numbers in PyISTS.

    """
    globals()["RANDOM_SEED"] = random_seed
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    logger.info(f"Have set the random seed as {random_seed} for numpy and pytorch.")


def get_random_seed() -> int:
    """Get the random seed used in PyISTS.

    Returns
    -------
    random_seed :
        The random seed used in PyISTS.

    """
    return RANDOM_SEED
