"""
UCR/UEA data set preprocessing module

This module provides functions to preprocess UCR/UEA time series datasets, including:
- data set division (training set: validation set: test set = 8:1:1)
- label conversion to integers
- data normalization
- calculate statistical features (mean, variance, peak-to-peak p2p)
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from pandas.core.dtypes.common import is_string_dtype

from pyists.classification.abcg.data_process.load import load_data
from pyists.utils.logging import logger
from pyists.utils.random import get_random_seed
from benchpots.utils import print_final_dataset_info


def preprocess_ucr_uea_datasets(
    data_name,
    smoother="GP",
    missing_rate=0.0,
    noise_level=0.0,
    **kwargs,
) -> dict:
    """Load and preprocess UCR/UEA dataset.

    Parameters
    ----------
    data_name : str
        name of the UCR/UEA dataset to load
    smoother : str
        smoothing method used, default "GP" (Gaussian process)
    missing_rate : float
        missing rate, default 0.0
    noise_level : float
        noise level, default 0.0
    **kwargs : dict
        other parameters

    Returns
    -------
    dict
        processed dataset dictionary
    """
    logger.info(
        f"Preprocess UCR/UEA dataset: {data_name}, smoothing method: {smoother}, missing rate: {missing_rate}, noise level: {noise_level}"
    )

    # Load data，using updated load_data interface
    data = load_data(data_name, smoother, missing_rate, noise_level)
    if data is None:
        raise ValueError(f"Failed to load dataset {data_name}")

    time_steps = data["time_steps"]
    X = data["X"]
    y = data["y"]
    mask = data["masks"]
    smooth_X = data["smooth_X"]

    y = np.array(y)

    # set random seed to ensure reproducibility
    seed = get_random_seed()

    # ensure dimension is correct
    if X.ndim == 2:
        X = X.reshape(X.shape[0], -1, 1)
    if mask is not None and mask.ndim == 2:
        mask = mask.reshape(mask.shape[0], -1)
    if smooth_X is not None and smooth_X.ndim == 2:
        smooth_X = smooth_X.reshape(smooth_X.shape[0], -1, 1)

    # split data set into training set and temporary test set (8:2)
    (
        time_steps_train,
        time_steps_temp,
        X_train,
        X_temp,
        y_train,
        y_temp,
        mask_train,
        mask_temp,
        smooth_X_train,
        smooth_X_temp,
    ) = train_test_split(
        time_steps, X, y, mask, smooth_X, train_size=0.8, random_state=seed
    )

    # split temporary test set into validation set and test set (1:1, equivalent to 1:1 of the whole data set)
    (
        time_steps_val,
        time_steps_test,
        X_val,
        X_test,
        y_val,
        y_test,
        mask_val,
        mask_test,
        smooth_X_val,
        smooth_X_test,
    ) = train_test_split(
        time_steps_temp,
        X_temp,
        y_temp,
        mask_temp,
        smooth_X_temp,
        test_size=0.5,
        random_state=seed,
    )

    # label encoding (if string type)
    le = None
    if is_string_dtype(y_train):
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)
        y_val = le.transform(y_val)
        y_test = le.transform(y_test)

        # save original shape for subsequent recovery
    X_train_shape = X_train.shape  # (n_train_samples, n_time_steps, n_features)
    X_val_shape = X_val.shape
    X_test_shape = X_test.shape

    # calculate static features (statistics)
    X_train_flat = X_train.reshape(X_train_shape[0], -1)
    X_val_flat = X_val.reshape(X_val_shape[0], -1)
    X_test_flat = X_test.reshape(X_test_shape[0], -1)

    train_static = get_static(time_steps_train, X_train_flat)
    val_static = get_static(time_steps_val, X_val_flat)
    test_static = get_static(time_steps_test, X_test_flat)

    # data normalization
    X_mean = np.nanmean(X_train_flat)
    X_std = np.nanstd(X_train_flat)
    train_X = (X_train_flat - X_mean) / X_std
    val_X = (X_val_flat - X_mean) / X_std
    test_X = (X_test_flat - X_mean) / X_std

    # restore original shape
    train_X = train_X.reshape(X_train_shape)
    val_X = val_X.reshape(X_val_shape)
    test_X = test_X.reshape(X_test_shape)

    # process smoothed data
    smooth_X_train_shape = smooth_X_train.shape
    smooth_X_val_shape = smooth_X_val.shape
    smooth_X_test_shape = smooth_X_test.shape

    smooth_X_train_flat = smooth_X_train.reshape(smooth_X_train_shape[0], -1)
    smooth_X_val_flat = smooth_X_val.reshape(smooth_X_val_shape[0], -1)
    smooth_X_test_flat = smooth_X_test.reshape(smooth_X_test_shape[0], -1)

    smooth_X_mean = np.nanmean(smooth_X_train_flat)
    smooth_X_std = np.nanstd(smooth_X_train_flat)
    smooth_X_train_norm = (smooth_X_train_flat - smooth_X_mean) / smooth_X_std
    smooth_X_val_norm = (smooth_X_val_flat - smooth_X_mean) / smooth_X_std
    smooth_X_test_norm = (smooth_X_test_flat - smooth_X_mean) / smooth_X_std

    # restore original shape of smoothed data
    smooth_X_train_norm = smooth_X_train_norm.reshape(smooth_X_train_shape)
    smooth_X_val_norm = smooth_X_val_norm.reshape(smooth_X_val_shape)
    smooth_X_test_norm = smooth_X_test_norm.reshape(smooth_X_test_shape)

    # assemble final processed dataset
    processed_dataset = {
        # general information
        "n_steps": train_X.shape[1],
        "n_features": train_X.shape[-1],
        "n_classes": len(np.unique(y_train)),
        # train set
        "train_X": train_X,
        "train_smooth_X": smooth_X_train_norm,
        "train_y": y_train,
        "train_time_steps": time_steps_train,
        "train_static": train_static,
        "train_X_mask": mask_train,
        # validation set
        "val_X": val_X,
        "val_smooth_X": smooth_X_val_norm,
        "val_y": y_val,
        "val_time_steps": time_steps_val,
        "val_static": val_static,
        "val_X_mask": mask_val,
        # test set
        "test_X": test_X,
        "test_smooth_X": smooth_X_test_norm,
        "test_y": y_test,
        "test_time_steps": time_steps_test,
        "test_static": test_static,
        "test_X_mask": mask_test,
    }

    # if label encoder is used, add it to the processed dataset
    if le is not None:
        processed_dataset["label_encoder"] = le

    print_final_dataset_info(train_X, val_X, test_X)
    logger.info(
        f"UCR/UEA dataset {data_name} preprocessed, division ratio training:validation:test = 8:1:1"
    )
    return processed_dataset


def get_static(t, X):
    """Extract static features from the input data.

    Parameters
    ----------
    t : array-like
            time steps of time series
    X : array-like
        time series data

    Returns
    -------
    array-like
        static features (mean, variance, peak-to-peak p2p)
    """
    mean = np.nanmean(X, axis=1)
    std = np.nanstd(X, axis=1)
    p2p = np.nanmax(X, axis=1) - np.nanmin(X, axis=1)
    # combine static features (only contain mean, variance, peak-to-peak)
    static_features = np.stack([mean, std, p2p], axis=1)
    return static_features
