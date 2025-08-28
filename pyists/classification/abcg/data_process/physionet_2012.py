"""Preprocessing module for PhysioNet 2012 dataset.

This module loads preprocessed PhysioNet 2012 data from local files and performs
data splitting and preprocessing for classification tasks.
"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :physionet_2012.py

import numpy as np
import os
from benchpots.utils import print_final_dataset_info
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pandas.core.dtypes.common import is_string_dtype
from pyists.utils.logging import logger
from pyists.utils.random import get_random_seed


def get_static(time_steps, X):
    """Get static features from the input data.

    Parameters
    ----------
    time_steps : numpy.ndarray
        Time steps array with shape [n_samples, n_steps]
    X : numpy.ndarray
        Input data with shape [n_samples, n_steps, n_features]

    Returns
    -------
    static_features : numpy.ndarray
        The static features with shape [n_samples, 4]
        Features: [mean, std, peak_to_peak, time_span]
    """
    # Calculate mean across time and features
    mean = np.nanmean(X, axis=(1, 2))

    # Calculate std across time and features
    std = np.nanstd(X, axis=(1, 2))

    # Calculate peak-to-peak across time and features
    p2p = np.nanmax(X, axis=(1, 2)) - np.nanmin(X, axis=(1, 2))

    # Calculate time span
    time_span = np.nanmax(time_steps, axis=1) - np.nanmin(time_steps, axis=1)

    # Stack features
    static_features = np.stack([mean, std, p2p, time_span], axis=1)

    # Handle NaN values
    static_features = np.nan_to_num(static_features, nan=0.0)

    return static_features


def preprocess_physionet2012(
    interpolation_method="supersmoother",
    missing_rate=0.0,
    noise_level=0.0,
    subset="all",
    **kwargs,
) -> dict:
    """Load and preprocess the PhysioNet 2012 dataset from local files.

    Parameters
    ----------
    interpolation_method : str, optional
        The interpolation method used in data preprocessing.
        Must be one of ['supersmoother', 'gaussian_process', 'linear'].
        Default is 'supersmoother'.
    missing_rate : float, optional
        The missing rate used in data preprocessing. Default is 0.0.
    noise_level : float, optional
        The noise level used in data preprocessing. Default is 0.0.
    subset : str, optional
        data subset, 'all', 'set-a', 'set-b', 'set-c', default 'all'.
    **kwargs
        Additional keyword arguments.

    Returns
    -------
    processed_dataset : dict
        A dictionary containing the processed PhysioNet 2012 dataset with keys:
        - n_steps: int, number of time steps
        - n_features: int, number of features
        - n_classes: int, number of classes (2 for binary classification)
        - scaler: StandardScaler, fitted scaler for features
        - train_X: numpy.ndarray, training time series data
        - train_y: numpy.ndarray, training labels
        - train_time_steps: numpy.ndarray, training time steps
        - train_static: numpy.ndarray, training static features
        - train_X_mask: numpy.ndarray, training data masks
        - val_X: numpy.ndarray, validation time series data
        - val_y: numpy.ndarray, validation labels
        - val_time_steps: numpy.ndarray, validation time steps
        - val_static: numpy.ndarray, validation static features
        - val_X_mask: numpy.ndarray, validation data masks
        - test_X: numpy.ndarray, test time series data
        - test_y: numpy.ndarray, test labels
        - test_time_steps: numpy.ndarray, test time steps
        - test_static: numpy.ndarray, test static features
        - test_X_mask: numpy.ndarray, test data masks
    """

    # build data file path
    root = os.getcwd()
    data_path = os.path.join(
        root,
        "pyists",
        "classification",
        "abcg",
        "data",
        "physionet2012",
        interpolation_method,
        str(missing_rate),
        str(noise_level),
        "physionet2012_dataset.npz",
    )

    # check if file exists
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Preprocessed data file not found at {data_path}. "
            f"Please run the load_funcs/physionet_2012.py script first to generate the data."
        )

    logger.info(f"Loading PhysioNet 2012 data from {data_path}")

    # Load data
    data = np.load(data_path, allow_pickle=True)

    time_steps = data["time_steps"]
    X = data["X"]
    y = data["y"]
    static_features_raw = data["static_features"]
    masks = data["masks"]
    variable_names = data["variable_names"]
    static_variable_names = data["static_variable_names"]
    smooth_X = data["X_smoothed"]

    # ===== add by zy：filter data according to subset =====
    # npz file does not save subset label directly, user needs to ensure y order is consistent with original data, 
    # and each sample order is consistent with original ts_id order when calling load_funcs/physionet_2012.py.
    # Here we assume a ts_id order file, or user can provide subset index.
    # Here we assume a ts_id order file (e.g. pyists/classification/abcg/data/physionet2012/ts_id_order.npy),
    # and original outcomes file (including subset label), we can filter data according to ts_id.
    ts_id_order_path = os.path.join(
        root,
        "pyists",
        "classification",
        "abcg",
        "data",
        "physionet2012",
        "ts_id_order.npy",
    )
    print(ts_id_order_path)

    # modify：check and read three independent Outcomes files
    outcomes_a_path = os.path.join(
        root,
        "pyists",
        "data",
        "dataset",
        "container",
        "physionet_2012",
        "Outcomes-a.txt",
    )
    outcomes_b_path = os.path.join(
        root,
        "pyists",
        "data",
        "dataset",
        "container",
        "physionet_2012",
        "Outcomes-b.txt",
    )
    outcomes_c_path = os.path.join(
        root,
        "pyists",
        "data",
        "dataset",
        "container",
        "physionet_2012",
        "Outcomes-c.txt",
    )

    # check if ts_id_order exists, and at least one Outcomes file exists
    outcomes_files_exist = (
        os.path.exists(outcomes_a_path)
        or os.path.exists(outcomes_b_path)
        or os.path.exists(outcomes_c_path)
    )

    if os.path.exists(ts_id_order_path) and outcomes_files_exist:
        ts_id_order = np.load(ts_id_order_path, allow_pickle=True)
        import pandas as pd

        # read and merge all available Outcomes files
        outcomes_dfs = []

        if os.path.exists(outcomes_a_path):
            df_a = pd.read_csv(outcomes_a_path, dtype={"RecordID": str})
            df_a["subset"] = "set-a"
            outcomes_dfs.append(df_a)

        if os.path.exists(outcomes_b_path):
            df_b = pd.read_csv(outcomes_b_path, dtype={"RecordID": str})
            df_b["subset"] = "set-b"
            outcomes_dfs.append(df_b)

        if os.path.exists(outcomes_c_path):
            df_c = pd.read_csv(outcomes_c_path, dtype={"RecordID": str})
            df_c["subset"] = "set-c"
            outcomes_dfs.append(df_c)

        # merge all dataframes
        if outcomes_dfs:
            outcomes = pd.concat(outcomes_dfs, ignore_index=True)
            outcomes["ts_id"] = outcomes["RecordID"].astype(str)

            # sort by ts_id_order
            outcomes = outcomes.set_index("ts_id").reindex(ts_id_order)

            if subset != "all":
                subset_lower = subset.lower()
                if subset_lower in ["set-a", "set-b", "set-c"]:
                    mask = outcomes["subset"].str.lower() == subset_lower
                    X = X[mask]
                    y = y[mask]
                    time_steps = time_steps[mask]
                    static_features_raw = static_features_raw[mask]
                    masks = masks[mask]
                    smooth_X = smooth_X[mask]
                else:
                    raise ValueError(
                        f"subset must be 'all', 'set-a', 'set-b', 'set-c', but received {subset}"
                    )
    elif subset != "all":
        raise RuntimeError(
            "ts_id_order.npy or Outcomes-*.txt not found, cannot filter data according to subset. Please generate these files first."
        )
    # ===== add by zy：subset filter end =====

    logger.info(
        f"Loaded data shapes - X: {X.shape}, y: {y.shape}, static: {static_features_raw.shape}"
    )
    logger.info(
        f"Variables: {len(variable_names)} time series, {len(static_variable_names)} static"
    )

    # 获取随机种子
    seed = get_random_seed()

    # ensure data dimension is correct
    if X.ndim == 2:
        X = X.reshape(X.shape[0], -1, 1)
    if masks.ndim == 2:
        masks = masks.reshape(masks.shape[0], -1, 1)

    # split data into 8:1:1 ratio
    n_samples = len(X)
    indices = np.arange(n_samples)

    train_indices, temp_indices = train_test_split(
        indices, train_size=0.8, random_state=seed, stratify=y
    )
    val_indices, test_indices = train_test_split(
        temp_indices, test_size=0.5, random_state=seed, stratify=y[temp_indices]
    )

    logger.info(
        f"Data split - Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}"
    )

    # split data
    train_X = X[train_indices]
    val_X = X[val_indices]
    test_X = X[test_indices]
    train_smooth_X = smooth_X[train_indices]
    val_smooth_X = smooth_X[val_indices]
    test_smooth_X = smooth_X[test_indices]

    train_y = y[train_indices]
    val_y = y[val_indices]
    test_y = y[test_indices]

    train_time_steps = time_steps[train_indices]
    val_time_steps = time_steps[val_indices]
    test_time_steps = time_steps[test_indices]

    train_static_raw = static_features_raw[train_indices]
    val_static_raw = static_features_raw[val_indices]
    test_static_raw = static_features_raw[test_indices]

    train_masks = masks[train_indices]
    val_masks = masks[val_indices]
    test_masks = masks[test_indices]

    # data normalization
    X_train_shape = train_X.shape
    X_val_shape = val_X.shape
    X_test_shape = test_X.shape

    # reshape data for normalization
    train_X_flat = train_X.reshape(X_train_shape[0], -1)
    val_X_flat = val_X.reshape(X_val_shape[0], -1)
    test_X_flat = test_X.reshape(X_test_shape[0], -1)

    # fit scaler
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X_flat)
    val_X_scaled = scaler.transform(val_X_flat)
    test_X_scaled = scaler.transform(test_X_flat)

    # reshape back to original shape
    train_X = train_X_scaled.reshape(X_train_shape)
    val_X = val_X_scaled.reshape(X_val_shape)
    test_X = test_X_scaled.reshape(X_test_shape)

    # calculate static features
    train_static = get_static(train_time_steps, train_X)
    val_static = get_static(val_time_steps, val_X)
    test_static = get_static(test_time_steps, test_X)

    # # normalize time series
    # train_X = (train_X - np.nanmean(train_X, axis=1, keepdims=True)) / (np.nanstd(train_X, axis=1, keepdims=True) + 1e-8)
    # val_X = (val_X - np.nanmean(val_X, axis=1, keepdims=True)) / (np.nanstd(val_X, axis=1, keepdims=True) + 1e-8)
    # test_X = (test_X - np.nanmean(test_X, axis=1, keepdims=True)) / (np.nanstd(test_X, axis=1, keepdims=True) + 1e-8)

    # # normalize time steps
    # train_time_steps = (train_time_steps - np.nanmin(train_time_steps, axis=1, keepdims=True)) / (
    #     np.nanmax(train_time_steps, axis=1, keepdims=True) - np.nanmin(train_time_steps, axis=1, keepdims=True) + 1e-8
    # )
    # val_time_steps = (val_time_steps - np.nanmin(val_time_steps, axis=1, keepdims=True)) / (
    #     np.nanmax(val_time_steps, axis=1, keepdims=True) - np.nanmin(val_time_steps, axis=1, keepdims=True) + 1e-8
    # )
    # test_time_steps = (test_time_steps - np.nanmin(test_time_steps, axis=1, keepdims=True)) / (
    #     np.nanmax(test_time_steps, axis=1, keepdims=True) - np.nanmin(test_time_steps, axis=1, keepdims=True) + 1e-8
    # )

    # handle NaN values
    train_X = np.nan_to_num(train_X, nan=0.0)
    val_X = np.nan_to_num(val_X, nan=0.0)
    test_X = np.nan_to_num(test_X, nan=0.0)

    train_time_steps = np.nan_to_num(train_time_steps, nan=0.0)
    val_time_steps = np.nan_to_num(val_time_steps, nan=0.0)
    test_time_steps = np.nan_to_num(test_time_steps, nan=0.0)

    # assemble final processed dataset
    processed_dataset = {
        # general information
        "n_steps": train_X.shape[1],
        "n_features": train_X.shape[-1],
        "n_classes": len(np.unique(train_y)),
        "scaler": scaler,
        # train set
        "train_X": train_X,
        "train_y": train_y,
        "train_time_steps": train_time_steps,
        "train_static": train_static,
        "train_X_mask": train_masks,
        "train_smooth_X": train_smooth_X,
        # validation set
        "val_X": val_X,
        "val_y": val_y,
        "val_time_steps": val_time_steps,
        "val_static": val_static,
        "val_X_mask": val_masks,
        "val_smooth_X": val_smooth_X,
                # test set
        "test_X": test_X,
        "test_y": test_y,
        "test_time_steps": test_time_steps,
        "test_static": test_static,
        "test_X_mask": test_masks,
        "test_smooth_X": test_smooth_X,
        # meta data
        "variable_names": variable_names,
        "static_variable_names": static_variable_names,
        "interpolation_method": interpolation_method,
        "missing_rate": missing_rate,
        "noise_level": noise_level,
    }

    print_final_dataset_info(train_X, val_X, test_X)
    return processed_dataset
