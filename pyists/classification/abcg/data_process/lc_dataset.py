"""

"""
import numpy as np
from benchpots.utils import print_final_dataset_info
from pandas.core.dtypes.common import is_string_dtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from pyists.classification.abcg.data_process.load import load_data
from pyists.utils.logging import logger
from pyists.utils.random import get_random_seed


# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :lc_dataset.py

def preprocess_lc_datasets(
        dataset_name,
        smoother,
        missing_rate,
        noise_level,
        **kwargs,
) -> dict:
    """Load and preprocess the dataset from UCR&UEA.

    Parameters
    ----------
    dataset_name:
        The name of the UCR_UEA dataset to be loaded. Must start with 'ucr_uea_'.
        Use tsdb.list() to get all available datasets.

    rate:
        The missing rate.

    pattern:
        The missing pattern to apply to the dataset.
        Must be one of ['point', 'subseq', 'block', 'time'].

    """

    assert dataset_name.lower() in ["asas", "linear", "macho", "wise", "ogle", "css",
                                    "gaia"], f"{dataset_name} is not a valid dataset name."

    data = load_data(dataset_name, smoother, missing_rate, noise_level)

    time_steps = data["time_steps"]
    X = data["X"]
    X_err = data["X_err"]
    y = data["y"]
    mask = data["masks"]
    smooth_X = data["smooth_X"]

    y = np.array(y)

    seed = get_random_seed()

    if X.ndim == 2:
        X = X.reshape(X.shape[0], -1, 1)
    if X_err is not None and X_err.ndim == 2:
        X_err = X_err.reshape(X_err.shape[0], -1, 1)
    if mask is not None and mask.ndim == 2:
        mask = mask.reshape(mask.shape[0], -1)
    if smooth_X is not None and smooth_X.ndim == 2:
        smooth_X = smooth_X.reshape(smooth_X.shape[0], -1, 1)

    time_steps_train, time_steps_test, X_train, X_test, X_err_train, X_err_test, y_train, y_test, mask_train, mask_test, smooth_X_train, smooth_X_test = train_test_split(
        time_steps, X, X_err, y, mask, smooth_X, train_size=0.8, random_state=seed
    )

    le = None
    if is_string_dtype(y_train):
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)
        y_test = le.transform(y_test)

    n_X_train = len(X_train)
    n_X_test = len(X_test)

    val_ids, test_ids = train_test_split(list(range(n_X_test)), test_size=0.5, random_state=seed)
    time_steps_val, X_val, X_err_val, y_val, mask_val, smooth_X_val = (
        time_steps_test[val_ids],
        X_test[val_ids],
        X_err_test[val_ids],
        y_test[val_ids],
        mask_test[val_ids],
        smooth_X_test[val_ids],
    )
    time_steps_test, X_test, X_err_test, y_test, mask_test, smooth_X_test = (
        time_steps_test[test_ids],
        X_test[test_ids],
        X_err_test[test_ids],
        y_test[test_ids],
        mask_test[test_ids],
        smooth_X_test[test_ids],
    )

    X_train_shape = X_train.shape  # (n_train_samples, n_time_steps, n_features)
    X_val_shape = X_val.shape
    X_test_shape = X_test.shape

    X_train = X_train.reshape(X_train_shape[0], -1)
    X_val = X_val.reshape(X_val_shape[0], -1)
    X_test = X_test.reshape(X_test_shape[0], -1)

    train_static = get_static(time_steps_train, X_train)
    val_static = get_static(time_steps_val, X_val)
    test_static = get_static(time_steps_test, X_test)

    X_mean = np.mean(X_train)
    X_std = np.std(X_train)
    train_X = (X_train-X_mean) / X_std
    val_X = (X_val-X_mean) / X_std
    test_X = (X_test-X_mean) / X_std

    train_X = train_X.reshape(X_train_shape)
    val_X = val_X.reshape(X_val_shape)
    test_X = test_X.reshape(X_test_shape)

    smooth_X_train_shape = smooth_X_train.shape
    smooth_X_val_shape = smooth_X_val.shape
    smooth_X_test_shape = smooth_X_test.shape

    smooth_X_train = smooth_X_train.reshape(smooth_X_train_shape[0], -1)
    smooth_X_val = smooth_X_val.reshape(smooth_X_val_shape[0], -1)
    smooth_X_test = smooth_X_test.reshape(smooth_X_test_shape[0], -1)

    smooth_X_mean = np.mean(smooth_X_train)
    smooth_X_std = np.std(smooth_X_train)
    smooth_X_train = (smooth_X_train-smooth_X_mean) / smooth_X_std
    smooth_X_val = (smooth_X_val-smooth_X_mean) / smooth_X_std
    smooth_X_test = (smooth_X_test-smooth_X_mean) / smooth_X_std

    smooth_X_train = smooth_X_train.reshape(smooth_X_train_shape)
    smooth_X_val = smooth_X_val.reshape(smooth_X_val_shape)
    smooth_X_test = smooth_X_test.reshape(smooth_X_test_shape)

    # # static normalization
    # train_static_mean = np.mean(train_static)
    # train_static_std = np.std(train_static)
    # train_static = (train_static-train_static_mean) / train_static_std
    # val_static = (val_static-train_static_mean) / train_static_std
    # test_static = (test_static-train_static_mean) / train_static_std

    # assemble the final processed data into a dictionary
    processed_dataset = {
        # general info
        "n_steps": train_X.shape[1],
        "n_features": train_X.shape[-1],
        # "scaler": scaler,
        "n_classes": len(np.unique(y_train)),
        # original data
        # train set
        "train_X": train_X,
        "train_smooth_X": smooth_X_train,
        "train_y": y_train,
        "train_time_steps": time_steps_train,
        "train_static": train_static,
        "train_X_mask": mask_train,
        # val set
        "val_X": val_X,
        "val_smooth_X": smooth_X_val,
        "val_y": y_val,
        "val_time_steps": time_steps_val,
        "val_static": val_static,
        "val_X_mask": mask_val,
        # test set
        "test_X": test_X,
        "test_smooth_X": smooth_X_test,
        "test_y": y_test,
        "test_time_steps": time_steps_test,
        "test_static": test_static,
        "test_X_mask": mask_test,
    }

    if le is not None:
        processed_dataset["label_encoder"] = le

    print_final_dataset_info(train_X, val_X, test_X)
    return processed_dataset


def get_static(t, X):
    """Get static features from the input data.

    Parameters
    ----------
    X:
        The input data.

    Returns
    -------
    static_features:
        The static features.
        :param X:
        :param t:

    """
    mean = np.mean(X, axis=1)
    std = np.std(X, axis=1)
    p2p = np.max(X, axis=1) - np.min(X, axis=1)
    period = np.max(t, axis=1) - np.min(t, axis=1)
    static_features = np.stack([mean, std, p2p, period], axis=1)
    return static_features
