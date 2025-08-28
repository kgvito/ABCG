#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
UCR/UEA dataset loading and preprocessing module for ABCG classification task.
Implements data loading, noise addition, missing value simulation and smoothing processing.
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from pyists.data.dataset.get_data.loading_funcs.ucr_uea_datasets import (
    load_ucr_uea_dataset,
)
from pyists.data.dataset.get_data.loading_funcs.lc_utils import pad_sequences
from pyists.utils.logging import logger
import warnings

warnings.filterwarnings("ignore")


def smooth(t, y, dy=None, t_new=None, smoother="GP", max_len=256):
    """Apply smoothing to time series data

    Parameters
    ----------
    t : array-like
        time points
    y : array-like
        time series values
    dy : array-like, optional
        error values
    t_new : array-like, optional
        new time points for interpolation
    smoother : str
        smoothing method ('GP', 'SS', 'SG')
    max_len : int
        maximum length of output sequence

    Returns
    -------
    array-like
        smoothed time series
    """
    if t_new is None:
        t_new = np.linspace(np.min(t), np.max(t), max_len)

    # Change to 1D
    t = t.reshape(-1)
    y = y.reshape(-1)
    if dy is not None:
        dy = dy.reshape(-1)

    if smoother == "GP":
        from pyists.data.dataset.utils.smoother import GaussianProcessSmoother

        smoother_obj = GaussianProcessSmoother()
        return smoother_obj.predict(y, t, dy, t_new, length=len(t_new))
    elif smoother == "SS":
        from pyists.data.dataset.utils.smoother import SuperSmoother

        smoother_obj = SuperSmoother()
        return smoother_obj.predict(y, t, dy, t_new, length=len(t_new))
    elif smoother == "SG":
        from pyists.data.dataset.utils.smoother import SavGolSmoother

        smoother_obj = SavGolSmoother()
        return smoother_obj.predict(y, t, dy, t_new, length=len(t_new))
    else:
        raise ValueError(f"Invalid smoothing method: {smoother}")


def add_missing(t, y, missing_rate=0.0):
    """Add missing values to time series

    Parameters
    ----------
    t : array-like
        time points
    y : array-like
        time series values
    missing_rate : float
        missing value ratio to add

    Returns
    -------
    tuple
            modified y, t arrays
    """
    if missing_rate > 0:
        # select the index of the randomly deleted points
        idx = np.random.choice(len(t), int(len(t) * missing_rate), replace=False)
        t[idx] = np.nan
        y[idx] = np.nan
        mask = np.ones(len(t))
        mask[idx] = 0
        t_ = np.delete(t, idx)
        y_ = np.delete(y, idx)
    return y_, t_, y, t, mask, idx


def add_noise(y, idx, noise_level=0.0):
    """Add noise to time series values

    Parameters
    ----------
    y : array-like
        time series values
    noise_level : float
        noise level to add

    Returns
    -------
    array-like
        time series with added noise
    """
    if noise_level > 0:
        scale = np.std(y[idx]) * noise_level
        noise = np.random.normal(0, scale, y[idx].shape)
        y[idx] = y[idx] + noise
    return y


def load_ucr_uea(
    data_name: str,
    local_path: str = None,
    smoother: str = "GP",
    missing_rate: float = 0.0,
    noise_level: float = 0.0,
    plot: bool = False,
):
    """Load and preprocess UCR/UEA dataset

    Parameters
    ----------
    data_name : str
        name of UCR/UEA dataset
    local_path : str, optional
        path of dataset directory, if None, use default path
    smoother : str
        smoothing method ('GP', 'SS', 'SG')
    missing_rate : float
        missing value ratio to add
    noise_level : float
        noise level to add
    plot : bool
        whether to save plots

    Returns
    -------
    dict
        processed dataset dictionary
    """
    logger.info(
        f"Load UCR/UEA dataset: {data_name}, missing rate: {missing_rate}, noise level: {noise_level}"
    )

    # set default path (if not provided)
    if local_path is None:
        root = os.getcwd()
        local_path = os.path.join(
            root,
            "pyists",
            "data",
            "dataset",
            "container",
            "ucr_uea_" + data_name if data_name[:8] != "ucr_uea" else data_name,
        )
    else:
        local_path = os.path.join(
            local_path,
            "ucr_uea_" + data_name if data_name[:8] != "ucr_uea" else data_name,
        )

        # Load dataset
    data = load_ucr_uea_dataset(local_path, data_name)
    if data is None:
        raise ValueError(f"Failed to load dataset {data_name}")

    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    # merge training and test data
    all_X = np.concatenate([X_train, X_test], axis=0)
    all_y = np.concatenate([y_train, y_test], axis=0)

    if all_X.shape[1] > 200 or all_X.shape[0] < 1000 or all_X.shape[0] > 5000:
        print(
            f"Dataset {data_name} does not meet the requirements, number: {all_X.shape[0]}, length: {all_X.shape[1]}"
        )
        return None

    # process each time series
    times, fluxes, masks, labels = [], [], [], []
    smooth_fluxes = []

    logger.info(f"Processing {len(all_X)} time series...")

    time_len = all_X.shape[2]

    for i in tqdm(range(len(all_X))):
        ts = all_X[i].reshape(-1)
        label = all_y[i]

        # create standardized time series
        time = np.linspace(0, 1, len(ts))

        # add missing values
        ts_, time_, ts, time_nan, mask, idx = add_missing(
            time, ts, missing_rate=missing_rate
        )

        # add noise
        ts = add_noise(ts, idx, noise_level=noise_level)

        try:
            # data validation and preprocessing - prevent SuperSmoother error
            if len(ts_) < 3:
                # if the number of valid points is too few, use linear interpolation directly
                t_new = np.linspace(np.min(time_), np.max(time_), time_len)
                smooth_ts = np.interp(t_new, time_, ts_)
            else:
                # check and process duplicate time points
                unique_indices = []
                seen_times = set()
                # print(time_)
                for j, t_val in enumerate(time_):
                    # use small tolerance to check duplicate points (handle floating point precision issues)
                    t_rounded = round(t_val, 10)
                    if t_rounded not in seen_times:
                        seen_times.add(t_rounded)
                        unique_indices.append(j)

                if len(unique_indices) != len(time_):
                    # if there are duplicate points, remove duplicates
                    time_ = time_[unique_indices]
                    ts_ = ts_[unique_indices]
                    logger.debug(
                            f"Series {i}: removed {len(time_) - len(unique_indices)} duplicate time points"
                    )

                # check the variability of the data
                if len(np.unique(ts_)) == 1:
                    # if all values are the same, use a constant value directly
                    t_new = np.linspace(np.min(time_), np.max(time_), time_len)
                    smooth_ts = np.full(time_len, ts_[0])
                elif len(unique_indices) < 3:
                    # if the number of points after deduplication is too few, use linear interpolation
                    t_new = np.linspace(np.min(time_), np.max(time_), time_len)
                    smooth_ts = np.interp(t_new, time_, ts_)
                else:
                    # normal smoothing processing
                    t_new = np.linspace(np.min(time_), np.max(time_), time_len)
                    smooth_ts = smooth(
                        time_, ts_, t_new=t_new, smoother=smoother, max_len=time_len
                    )
        except Exception as e:
            # revert to linear interpolation
            time_new = np.linspace(np.min(time_), np.max(time_), time_len)
            smooth_ts = np.interp(time_new, time_, ts_)

        if plot and i < 5:  # for visualization, plot the first 5 series
            import matplotlib.pyplot as plt

            root = os.getcwd()
            save_path = os.path.join(
                root, "pyists", "classification", "abcg", "data", "ucr_uea", "plots"
            )
            os.makedirs(save_path, exist_ok=True)

            plt.figure(figsize=(12, 4))
            plt.subplot(1, 2, 1)
            plt.plot(time_, ts_, "o-", alpha=0.7, label="Original data")
            plt.title(f"Original series {i}")
            plt.legend()

            plt.subplot(1, 2, 2)
            plt.plot(
                np.linspace(0, 1, len(smooth_ts)),
                smooth_ts,
                "-",
                alpha=0.7,
                label="Smoothed",
            )
            plt.title(f"Smoothed series {i}")
            plt.legend()

            plt.tight_layout()
            plt.savefig(os.path.join(save_path, f"{data_name}_series_{i}.png"))
            plt.close()

        # add to list
        times.append(time_nan)
        fluxes.append(ts)  # ensure 2D shape
        smooth_fluxes.append(smooth_ts)
        masks.append(mask)
        labels.append(label)

    # verify data consistency
    if len(times) != len(fluxes) or len(fluxes) != len(labels):
        raise ValueError(
            f"Data length mismatch: times={len(times)}, fluxes={len(fluxes)}, "
            f"labels={len(labels)}"
        )
    time_steps = np.stack(times, axis=0)
    fluxes = np.stack(fluxes, axis=0)
    smooth_fluxes = np.stack(smooth_fluxes, axis=0)
    labels = np.stack(labels, axis=0)

    print(time_steps.shape, fluxes.shape, smooth_fluxes.shape, labels.shape)

    # create output dictionary
    processed_data = {
        "time_steps": time_steps,
        "X": fluxes,
        "y": labels,
        "masks": masks,
        "smooth_X": smooth_fluxes,
    }

    # save processed data
    root = os.getcwd()
    save_dir = os.path.join(
        root,
        "pyists",
        "classification",
        "abcg",
        "data",
        "ucr_uea",
        data_name,
        str(smoother),
        str(missing_rate),
        str(noise_level),
    )
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, f"{data_name}_processed.npz")
    np.savez(save_path, **processed_data)

    logger.info(
        f"UCR/UEA dataset {data_name} has been processed and saved to {save_path}. "
        f"Total number of samples: {len(labels)}, missing rate: {missing_rate}, noise level: {noise_level}"
    )

    return processed_data


if __name__ == "__main__":
    # example usage
    root = os.getcwd()
    local_path = os.path.join(root, "pyists", "data", "dataset", "container")

    # example dataset names (available in UCR/UEA archive)
    dataset_names = [
        "Yoga",
    ]
    missing_rates = [0.7, 0.9]
    noise_levels = [0.1]

    for dataset_name in dataset_names:
        for missing_rate in missing_rates:
            for noise_level in noise_levels:
                try:
                    data = load_ucr_uea(
                        data_name=dataset_name,
                        local_path=local_path,
                        smoother="GP",
                        missing_rate=missing_rate,
                        noise_level=noise_level,
                        plot=False,
                    )
                    print(
                        f"Successfully processed {dataset_name}, missing_rate={missing_rate}, noise_level={noise_level}"
                    )
                except Exception as e:
                    print(f"Failed to process {dataset_name}: {e}")

    missing_rates = [0.1]
    noise_levels = [0.3, 0.5, 0.7, 0.9]

    for dataset_name in dataset_names:
        for missing_rate in missing_rates:
            for noise_level in noise_levels:
                try:
                    data = load_ucr_uea(
                        data_name=dataset_name,
                        local_path=local_path,
                        smoother="GP",
                        missing_rate=missing_rate,
                        noise_level=noise_level,
                        plot=False,
                    )
                    print(
                        f"Successfully processed {dataset_name}, missing_rate={missing_rate}, noise_level={noise_level}"
                    )
                except Exception as e:
                    print(f"Failed to process {dataset_name}: {e}")
