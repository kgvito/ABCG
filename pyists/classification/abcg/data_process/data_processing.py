from pyists.classification.abcg.data_process.lc_dataset import preprocess_lc_datasets
from pyists.classification.abcg.data_process.ucr_uea_dataset import (
    preprocess_ucr_uea_datasets,
)
from pyists.classification.abcg.data_process.physionet_2012 import (
    preprocess_physionet2012,
)
from pyists.classification.abcg.data_process.ucr_uea_dataset import preprocess_ucr_uea_datasets


def preprocess_data(dataset_name, smoother, missing_rate, noise_level, subset="set-a"):
    """
    Preprocess the data for ABCG model.

    Parameters
    ----------
    dataset_name: str
        The name of the dataset.
    smoother: str
        The smoother to use.
    missing_rate: float
        The missing rate.
    noise_level: float
        The noise level.
    """
    print(dataset_name)
    if dataset_name.lower() in [
        "asas",
        "linear",
        "macho",
        "wise",
        "ogle",
        "css",
        "gaia",
    ]:
        processed_dataset = preprocess_lc_datasets(
            dataset_name, smoother, missing_rate, noise_level
        )
        return processed_dataset
    # 如果以ucr_uea_开头
    elif dataset_name.lower()[:8] == "ucr_uea_":
        processed_dataset = preprocess_ucr_uea_datasets(
            dataset_name, smoother, missing_rate, noise_level
        )
        return processed_dataset
    elif dataset_name.lower() == "physionet_2012":
        processed_dataset = preprocess_physionet2012(
            smoother, missing_rate, noise_level, subset=subset
        )
        return processed_dataset
    else:
        raise ValueError("Invalid dataset name.")
