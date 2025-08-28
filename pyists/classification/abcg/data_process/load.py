import numpy as np
import os


def load_data(dataset_name, smoother, missing_rate, noise_level):
    """

    Parameters
    ----------
    dataset_name : str
        dataset type name (e.g. "asas", "linear", "macho", "ucr_uea", etc.)
    smoother : str
        smoothing method used
    missing_rate : float
        missing rate
    noise_level : float
        noise level
    Returns
    -------
    dict
        loaded dataset
    """
    root = os.getcwd()
    path = os.path.join(root, "pyists", "classification", "abcg", "data")
    print(dataset_name[:8])
    if "ucr_uea" in dataset_name:
        # process UCR/UEA dataset, path needs to contain specific dataset name
        path = os.path.join(
            path,
            dataset_name,
            str(smoother),
            str(missing_rate),
            str(noise_level),
        )
        data = np.load(os.path.join(path, f"{dataset_name[8:]}_processed.npz"))
    else:
        # process other types of dataset
        path = os.path.join(
            path, dataset_name, str(smoother), str(missing_rate), str(noise_level)
        )
        data = np.load(os.path.join(path, f"{dataset_name}_dataset.npz"))

    return data
