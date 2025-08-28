"""

"""
# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :lc_dataset.py

from ast import main
from math import e
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from pyists.data.dataset.get_data.loading_funcs.lc_utils import pad_sequences, get_period, fold
from pyists.data.dataset.utils.miss_value.missingness import create_missingness
from pyists.utils.logging import logger
import warnings
warnings.filterwarnings("ignore")

def smooth(t,y,dy=None,t_new=None, smoother="GP", max_len=256):
    if t_new is None:
        t_new = np.linspace(np.min(t), np.max(t), max_len)
    # Change to 1D
    t = t.reshape(-1)
    y = y.reshape(-1)
    if dy is not None:
        dy = dy.reshape(-1)
    if smoother == "GP":
        from pyists.data.dataset.utils.smoother import GaussianProcessSmoother
        smoother = GaussianProcessSmoother()
        return smoother.predict(y,t,dy,t_new,length=len(t_new))
    elif smoother == "SS":
        from pyists.data.dataset.utils.smoother import SuperSmoother
        smoother = SuperSmoother()
        return smoother.predict(y,t,dy,t_new,length=len(t_new))
    elif smoother == "SG":
        from pyists.data.dataset.utils.smoother import SavGolSmoother
        smoother = SavGolSmoother()
        return smoother.predict(y,t,dy,t_new,length=len(t_new))
    else:
        raise ValueError(f"Invalid smoother: {smoother}")
    
def add_missing(t,y,dy=None, missing_rate=0.0):
    if missing_rate > 0:
        # Select random coordinates of points to keep
        idx = np.random.choice(len(t), int(len(t) * missing_rate), replace=False)
        t = np.delete(t, idx)
        y = np.delete(y, idx)
        if dy is not None:
            dy = np.delete(dy, idx)
    return y, dy, t
        
def add_noise(y, noise_level=0.0):
    if noise_level > 0:
        scale = np.std(y) * noise_level
        noise = np.random.normal(0, scale, y.shape)
        y = y + noise
    return y

def load_asas(
        local_path: str,
        max_len: int = 256,
        smoother="GP",
        missing_rate=0.0,
        noise_level=0.0,
        padding='center',
        truncating='random',
        interpolation_mode='linear',
        fill_value: str = 'mean',
        fold_period: bool = True,
        period_scale: float = 2.,
        center: bool = True,
        plot: bool = False,
):
    logger.info(f"Loading ASAS, missing_rate: {missing_rate}, noise_level: {noise_level}")

    meta_info = pd.read_csv(os.path.join(local_path,'ASAS', 'ASAS_dataset.dat'))

    # Get data from each column
    indices, file_paths, class_labels, length = meta_info.iloc[:, 0], meta_info.iloc[:, 1], meta_info.iloc[:,
                                                                                            2], meta_info.iloc[:, 3]

    data_paths = [os.path.join(local_path, file_path) for file_path in file_paths]


    # Iterate through all files in data_path, find files corresponding to data_paths, and read data
    times, fluxes, flux_errs, labels = [], [], [], []
    smooth_fluxes=[]
    logger.info("Loading ASAS dataset...")
    for i in tqdm(range(len(data_paths))):
        data_path = data_paths[i]
        if os.path.exists(data_path):
            
            # Read txt file
            lc = pd.read_csv(str(data_path), header=None)
            # Delete first row
            lc = lc.drop(0)
            time = lc.iloc[:, 0].values
            if len(time) < 20:
                continue
            flux = lc.iloc[:, 1].values
            flux_err = lc.iloc[:, 2].values
            flux = np.expand_dims(flux, axis=-1)
            flux_err = np.expand_dims(flux_err, axis=-1)

            time, flux, flux_err = np.array(time, dtype=np.float32), np.array(flux, dtype=np.float32), np.array(
                flux_err, dtype=np.float32)

            if fold_period:
                period = get_period(time, flux, flux_err, min_freq=0.001, max_freq=50., window_num=500000)
                time, flux, flux_err = fold(time, flux, flux_err, period=period,
                                            period_scale=period_scale,
                                            center=center)
                
            # Add missing values
            flux, flux_err, time = add_missing(time, flux, flux_err, missing_rate=missing_rate)

            # Add noise
            flux = add_noise(flux, noise_level=noise_level)

            try:
                # Get time, flux, and flux_err without nan
                time_temp, flux_temp, flux_err_temp = time[~np.isnan(flux)], flux[~np.isnan(flux)], flux_err[~np.isnan(flux)]

                # Smooth
                smooth_flux = smooth(time_temp, flux_temp, flux_err_temp, smoother=smoother)
            except Exception as e:
                logger.error(f"Error occurred when processing {data_path}. Error message: {e}, changge to linear interpolation.")
                # Linear interpolation and prediction on equidistant sampling
                time_new = np.linspace(np.min(time), np.max(time), max_len)
                smooth_flux = np.interp(time_new, time, flux)
                
            if plot:
                import matplotlib.pyplot as plt
                root = os.getcwd()
                save_path = os.path.join(root, "pyists", "classification", "abcg", "data", "asas", "plots")
                os.makedirs(save_path, exist_ok=True)
                plt.figure(figsize=(10, 5))
                plt.scatter(time, flux)
                new_t = np.linspace(np.min(time), np.max(time), len(smooth_flux))
                plt.plot(new_t, smooth_flux)
                plt.savefig(os.path.join(save_path, f"asas_plot_smooth_{i}.png"))
                plt.show()
                plt.close()

            # Add to list
            smooth_fluxes.append(smooth_flux)
            times.append(time)
            fluxes.append(flux)
            flux_errs.append(flux_err)
            labels.append(class_labels[i])
    # If the lengths of times, fluxes and flux_errs are inconsistent, throw an exception
    if len(times) != len(fluxes) or len(fluxes) != len(flux_errs) or len(flux_errs) != len(labels):
        raise ValueError("The length of times, fluxes, flux_errs and labels are not equal. " +
                         f"Times length: {len(times)}, fluxes length: {len(fluxes)}, flux_errs length: {len(flux_errs)}, labels length: {len(labels)}")
    # If the length of times and labels are inconsistent, throw an exception
    if len(times) != len(labels):
        raise ValueError(
            f"The length of times and labels are not equal." +
            f"Times length: {len(times)}, but labels length: {len(labels)}")
    # Calculate the longest sequence length
    times, fluxes, flux_errs, masks = pad_sequences(times, fluxes, flux_errs, max_len=max_len, padding=padding,
                                                    truncating=truncating,
                                                    interpolation_mode=interpolation_mode, fill_value=fill_value)
    # Convert data to dictionary format
    data = {'time_steps': times, 'X': fluxes, 'y': labels, 'X_err': flux_errs, 'masks': masks, 'smooth_X': smooth_fluxes}
    # Save data
    root = os.getcwd()
    path = os.path.join(root, "pyists", "classification", "abcg", "data", "asas")
    save_path = os.path.join(path, str(smoother), str(missing_rate), str(noise_level))
    os.makedirs(save_path, exist_ok=True)
    np.savez(os.path.join(save_path, "asas_dataset.npz"), **data)
    logger.info(f"ASAS dataset saved to {save_path}, missing_rate: {missing_rate}, noise_level: {noise_level}")
    return data

if __name__ == "__main__":
    root = os.getcwd()
    local_path = os.path.join(root, "pyists", "data", "dataset", "container", "asas")
    # data = load_asas(local_path=local_path, max_len=256, smoother="SS", missing_rate=0., noise_level=0., plot=False)
    missing_rates = [0.1, 0.3, 0.5, 0.7, 0.9]
    noise_levels = [0.1]   
    for missing_rate in missing_rates:
        for noise_level in noise_levels:
            data = load_asas(local_path=local_path, max_len=256, smoother="SS", missing_rate=missing_rate, noise_level=noise_level, plot=False)

    missing_rates = [0.1]
    noise_levels = [0.3,0.5 , 0.7, 0.9]   
    for missing_rate in missing_rates:
        for noise_level in noise_levels:
            data = load_asas(local_path=local_path, max_len=256, smoother="SS", missing_rate=missing_rate, noise_level=noise_level, plot=False)

    missing_rates = [0.1, 0.3, 0.5, 0.7, 0.9]
    noise_levels = [0.1]   
    for missing_rate in missing_rates:
        for noise_level in noise_levels:
            data = load_asas(local_path=local_path, max_len=256, smoother="GP", missing_rate=missing_rate, noise_level=noise_level, plot=False)
            
    missing_rates = [0.1]
    noise_levels = [0.3,0.5 , 0.7, 0.9]   
    for missing_rate in missing_rates:
        for noise_level in noise_levels:
            data = load_asas(local_path=local_path, max_len=256, smoother="GP", missing_rate=missing_rate, noise_level=noise_level, plot=False)