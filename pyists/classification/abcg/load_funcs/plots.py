from ast import main
import matplotlib.pyplot as plt
import os
import pandas as pd
from pyists.utils.logging import logger
import numpy as np
from tqdm import tqdm
from pyists.data.dataset.get_data.loading_funcs.lc_utils import get_period, fold
from pyists.classification.abcg.load_funcs.asas import smooth


class Plots:
    def __init__(
        self,
        save_path: str,
        data_name: str,
        font_family: str = "Times New Roman",
        idx=None,
        save_name: str = "raw_data",
        local_path: str = None,
    ):
        self.save_path = save_path
        os.makedirs(self.save_path, exist_ok=True)
        self.data_name = data_name
        self.font_family = font_family
        self.idx = idx
        self.save_name = save_name
        plt.rcParams["font.family"] = self.font_family
        self.load_data(local_path)
        

    def load_data(self, local_path: str):
        meta_info = pd.read_csv(os.path.join(local_path, "ASAS", "ASAS_dataset.dat"))

        # Get data from each column
        indices, file_paths, class_labels, length = (
            meta_info.iloc[:, 0],
            meta_info.iloc[:, 1],
            meta_info.iloc[:, 2],
            meta_info.iloc[:, 3],
        )

        data_paths = [os.path.join(local_path, file_path) for file_path in file_paths]

        # Iterate through all files in data_path, find files corresponding to data_paths, and read data
        times, fluxes, flux_errs, labels = [], [], [], []
        smooth_fluxes = []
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

                time, flux, flux_err = (
                    np.array(time, dtype=np.float32),
                    np.array(flux, dtype=np.float32),
                    np.array(flux_err, dtype=np.float32),
                )
                times.append(time)
                fluxes.append(flux)
                flux_errs.append(flux_err)

                label = class_labels[i]
                labels.append(label)
        self.times = times
        self.fluxes = fluxes
        self.flux_errs = flux_errs
        self.labels = labels

    def plot_raw_data(
        self,
        inverse_y: bool = False,
        save_name: str = "raw_data",
        x_label: str = "Time (HJD)",
        y_label: str = "Flux (mag)",
    ):
        times = self.times
        fluxes = self.fluxes
        flux_errs = self.flux_errs
        labels = self.labels

        if len(self.idx) > 1:
            for i in range(len(self.idx)):
                time = times[i].flatten()
                flux = fluxes[i].flatten()
                flux_err = flux_errs[i].flatten()
                label = labels[i]

                plt.figure(figsize=(10, 5))
                if inverse_y:
                    plt.errorbar(time, -flux, yerr=flux_err, fmt="o", label=label)
                else:
                    plt.errorbar(time, flux, yerr=flux_err, fmt="o", label=label)
                plt.xlabel(x_label, fontsize=14)
                plt.ylabel(y_label, fontsize=14)
                plt.legend(fontsize=14)
                save_path = os.path.join(
                    self.save_path,
                    self.data_name,
                    f"{self.save_name}_{self.idx[i]}_raw.pdf",
                )
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                logger.info(f"Saving raw data to {save_path}")
                plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
                plt.close()
        else:
            plt.figure(figsize=(10, 5))
            if inverse_y:
                plt.errorbar(time, -flux, yerr=flux_err, fmt="o", label=label)
            else:
                plt.errorbar(time, flux, yerr=flux_err, fmt="o", label=label)
            plt.xlabel(x_label, fontsize=14)
            plt.ylabel(y_label, fontsize=14)
            plt.legend(fontsize=14)
            save_path = os.path.join(
                self.save_path, self.data_name, f"{self.save_name}_{self.idx}_raw.pdf"
            )
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            logger.info(f"Saving raw data to {save_path}")
            plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
            plt.close()

    def plot_fold_data(
        self,
        inverse_y: bool = False,
        save_name: str = "fold_data",
        x_label: str = "Time (HJD)",
        y_label: str = "Flux (mag)",
    ):
        times = self.times
        fluxes = self.fluxes
        flux_errs = self.flux_errs
        labels = self.labels
        period_scale = 2.
        center = True

        fold_times, fold_fluxes, fold_flux_errs = [], [], []
        if len(self.idx) > 1:
            for i in range(len(self.idx)):
                time = times[i].flatten()
                flux = fluxes[i].flatten()
                flux_err = flux_errs[i].flatten()
                label = labels[i]
                
                time = np.array(time, dtype=np.float32)
                flux = np.array(flux, dtype=np.float32)
                flux_err = np.array(flux_err, dtype=np.float32)

                
                
                period = get_period(time, flux, flux_err, min_freq=0.001, max_freq=50., window_num=500000)
                time, flux, flux_err = fold(time, flux, flux_err, period=period,
                                            period_scale=period_scale,
                                            center=center)
                fold_times.append(time)
                fold_fluxes.append(flux)
                fold_flux_errs.append(flux_err)

                if inverse_y:
                    plt.errorbar(time, -flux, yerr=flux_err, fmt="o", label=label)
                else:
                    plt.errorbar(time, flux, yerr=flux_err, fmt="o", label=label)
                save_path = os.path.join(
                    self.save_path,
                    self.data_name,
                    f"{self.save_name}_{self.idx[i]}_fold.pdf",
                )
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.xlabel(x_label, fontsize=14)
                plt.ylabel(y_label, fontsize=14)
                plt.legend(fontsize=14)
                plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
                plt.close()
                logger.info(f"Saving fold data to {save_path}")
        else:
            time = times[0].flatten()
            flux = fluxes[0].flatten()
            flux_err = flux_errs[0].flatten()
            label = labels[0]
            period = get_period(time, flux, flux_err, min_freq=0.001, max_freq=50., window_num=500000)
            time, flux, flux_err = fold(time, flux, flux_err, period=period,
                                        period_scale=period_scale,
                                        center=center)
            fold_times.append(time)
            fold_fluxes.append(flux)
            fold_flux_errs.append(flux_err)

            if inverse_y:
                plt.errorbar(time, -flux, yerr=flux_err, fmt="o", label=label)
            else:
                plt.errorbar(time, flux, yerr=flux_err, fmt="o", label=label)
            save_path = os.path.join(
                self.save_path, self.data_name, f"{self.save_name}_fold.pdf"
            )
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.xlabel(x_label, fontsize=14)
            plt.ylabel(y_label, fontsize=14)
            plt.legend(fontsize=14)
            plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
            plt.close()
            logger.info(f"Saving fold data to {save_path}")

        self.fold_times = fold_times
        self.fold_fluxes = fold_fluxes
        self.fold_flux_errs = fold_flux_errs

    def plot_smooth_data(
        self,
        smoother="GP",
        max_len=256,
        inverse_y: bool = False,
        x_label: str = "Time (HJD)",
        y_label: str = "Flux (mag)",
    ):
        if self.fold_times is not None and self.fold_fluxes is not None and self.fold_flux_errs is not None:
            smooth_fluxes = []
            if len(self.idx) > 1:
                for i in range(len(self.fold_times)):
                    time = self.fold_times[i].flatten()
                    flux = self.fold_fluxes[i].flatten()
                    flux_err = self.fold_flux_errs[i].flatten()
                    label = self.labels[i]
                    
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
                    smooth_fluxes.append(smooth_flux)
                    # 线的颜色都统一使用橘黄色
                    plt.plot(np.linspace(np.min(time), np.max(time), max_len), smooth_flux, label="smooth", linewidth=3)
                    save_path = os.path.join(
                        self.save_path,
                        self.data_name,
                        f"{self.save_name}_{self.idx[i]}_{smoother}.pdf",
                    )
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    plt.xlabel(x_label, fontsize=14)
                    plt.ylabel(y_label, fontsize=14)
                    plt.legend(fontsize=14)
                    plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
                    plt.close()
                    logger.info(f"Saving smooth data to {save_path}")
            else:
                time = self.fold_times.flatten()
                flux = self.fold_fluxes.flatten()
                flux_err = self.fold_flux_errs.flatten()
                label = self.labels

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
                smooth_fluxes.append(smooth_flux)
                plt.plot(np.linspace(np.min(time), np.max(time), max_len), smooth_flux, label="smooth", linewidth=3)
                save_path = os.path.join(
                    self.save_path,
                    self.data_name,
                    f"{self.save_name}_{smoother}.pdf",
                )
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.xlabel(x_label, fontsize=14)
                plt.ylabel(y_label, fontsize=14)
                plt.legend(fontsize=14)
                plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
                plt.close()
                logger.info(f"Saving smooth data to {save_path}")

            self.smooth_fluxes = smooth_fluxes

    def plot_fold_and_smooth_data(
        self,
        smoother="GP",
        max_len=256,
        inverse_y: bool = False,
        x_label: str = "Time (HJD)",
        y_label: str = "Flux (mag)",
    ):
        if self.fold_times is not None and self.fold_fluxes is not None and self.fold_flux_errs is not None:
            if len(self.idx) > 1:
                for i in range(len(self.fold_times)):
                    time = self.fold_times[i].flatten()
                    flux = self.fold_fluxes[i].flatten()
                    flux_err = self.fold_flux_errs[i].flatten()
                    smooth_flux = self.smooth_fluxes[i].flatten()
                    label = self.labels[i]

                    if inverse_y:
                        plt.errorbar(time, -flux, yerr=flux_err, fmt="o", label=label, alpha=0.6, zorder=1)
                    else:
                        plt.errorbar(time, flux, yerr=flux_err, fmt="o", label=label, alpha=0.6, zorder=1)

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

                    plt.plot(np.linspace(np.min(time), np.max(time), max_len), smooth_flux, label="smooth", linewidth=3, zorder=2)
                    
                    plt.xlabel(x_label, fontsize=14)
                    plt.ylabel(y_label, fontsize=14)
                    plt.legend(fontsize=14)
                    save_path = os.path.join(
                        self.save_path,
                        self.data_name,
                        f"{self.save_name}_{self.idx[i]}_fold_and_{smoother}.pdf",
                    )
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
                    plt.close()
                    logger.info(f"Saving fold and smooth data to {save_path}")
            else:
                time = self.fold_times.flatten()
                flux = self.fold_fluxes.flatten()
                flux_err = self.fold_flux_errs.flatten()
                smooth_flux = self.smooth_fluxes.flatten()
                label = self.labels
                if inverse_y:
                    plt.errorbar(time, -flux, yerr=flux_err, fmt="o", label=label, alpha=0.6, zorder=1)
                else:
                    plt.errorbar(time, flux, yerr=flux_err, fmt="o", label=label, alpha=0.6, zorder=1)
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
                plt.plot(np.linspace(np.min(time), np.max(time), max_len), smooth_flux, label="smooth", linewidth=3, zorder=2)
                plt.xlabel(x_label, fontsize=14)    
                plt.ylabel(y_label, fontsize=14)
                plt.legend(fontsize=14)
                save_path = os.path.join(
                    self.save_path,
                    self.data_name,
                    f"{self.save_name}_{self.idx}_fold_and_{smoother}.pdf",
                )
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
                plt.close()
                logger.info(f"Saving fold and smooth data to {save_path}")

    def plot_fold_and_all_smooth_data(
        self,
        smoothers=["GP", "SS"],
        max_len=256,
        inverse_y: bool = False,
        x_label: str = "Time (HJD)",
        y_label: str = "Flux (mag)",
    ):
        if self.fold_times is not None and self.fold_fluxes is not None and self.fold_flux_errs is not None:
            if len(self.idx) > 1:
                for i in range(len(self.fold_times)):
                    time = self.fold_times[i].flatten()
                    flux = self.fold_fluxes[i].flatten()
                    flux_err = self.fold_flux_errs[i].flatten()
                    label = self.labels[i]

                    if inverse_y:
                        plt.errorbar(time, -flux, yerr=flux_err, fmt="o", label=label, alpha=0.6, zorder=1)
                    else:
                        plt.errorbar(time, flux, yerr=flux_err, fmt="o", label=label, alpha=0.6, zorder=1)

                    for smoother in smoothers:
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

                        plt.plot(np.linspace(np.min(time), np.max(time), max_len), smooth_flux, label=smoother, linewidth=3, zorder=2, alpha=0.8)
                    
                    plt.xlabel(x_label, fontsize=14)
                    plt.ylabel(y_label, fontsize=14)
                    plt.legend(fontsize=14)
                    save_path = os.path.join(
                        self.save_path,
                        self.data_name,
                        f"{self.save_name}_{self.idx[i]}_fold_and_{smoothers}.pdf",
                    )
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
                    plt.close()
                    logger.info(f"Saving fold and smooth data to {save_path}")
            else:
                time = self.fold_times.flatten()
                flux = self.fold_fluxes.flatten()
                flux_err = self.fold_flux_errs.flatten()
                label = self.labels
                if inverse_y:
                    plt.errorbar(time, -flux, yerr=flux_err, fmt="o", label=label, alpha=0.6, zorder=1)
                else:
                    plt.errorbar(time, flux, yerr=flux_err, fmt="o", label=label, alpha=0.6, zorder=1)
                for smoother in smoothers:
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
                    plt.plot(np.linspace(np.min(time), np.max(time), max_len), smooth_flux, label=smoother, linewidth=3, zorder=2, alpha=0.8)
                plt.xlabel(x_label, fontsize=14)    
                plt.ylabel(y_label, fontsize=14)
                plt.legend(fontsize=14)
                save_path = os.path.join(
                    self.save_path,
                    self.data_name,
                    f"{self.save_name}_{self.idx}_fold_and_{smoothers}.pdf",
                )
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
                plt.close()
                logger.info(f"Saving fold and smooth data to {save_path}")
    
    def plot_all_fold_data(
        self,
        inverse_y: bool = False,
        x_label: str = "Time (HJD)",
        y_label: str = "Flux (mag)",
    ):
        plt.rcParams["font.family"] = "Times New Roman"
        # 使用统一的xlabel和ylabel
        if self.fold_times is not None and self.fold_fluxes is not None and self.fold_flux_errs is not None:
            if len(self.idx) > 1:
                num = len(self.idx)
                fig, axs = plt.subplots(num-2, 1, figsize=(20, 5*(num-2)))
                for i in range(num-2):
                    time = self.fold_times[i+2].flatten()
                    flux = self.fold_fluxes[i+2].flatten()
                    flux_err = self.fold_flux_errs[i+2].flatten()
                    label = self.labels[i+2]
                    
                    if inverse_y:
                        axs[i].errorbar(time, -flux, yerr=flux_err, fmt="o", label=label, alpha=0.6, zorder=1)
                    else:
                        axs[i].errorbar(time, flux, yerr=flux_err, fmt="o", label=label, alpha=0.6, zorder=1)
                    
                    # axs[i].set_xlabel(x_label, fontsize=14)
                    # axs[i].set_ylabel(y_label, fontsize=14)
                    axs[i].legend(fontsize=24)
                # 使用统一的xlabel和ylabel
                fig.supxlabel(x_label, fontsize=24, y=0.08)
                fig.supylabel(y_label, fontsize=24, x=0.08)
                save_path = os.path.join(
                    self.save_path,
                    self.data_name,
                    f"{self.save_name}_all_fold.pdf",
                )
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
                plt.close()
                logger.info(f"Saving all fold data to {save_path}")

if __name__ == "__main__":
    root = os.getcwd()
    save_path = os.path.join(root, "pyists", "classification", "abcg", "plots")
    plots = Plots(
        save_path=save_path,
        data_name="ASAS",
        font_family="Times New Roman",
        idx=[0,1,2, 3, 4],
        save_name="raw_data",
        local_path=os.path.join(root, "pyists", "data", "dataset", "container", "asas"),
    )

    plots.plot_raw_data(
        inverse_y=False,
    )
    plots.plot_fold_data(
        inverse_y=False,
    )
    plots.plot_smooth_data(
        smoother="GP",
    )
    plots.plot_smooth_data(
        smoother="SS",
    )
    plots.plot_fold_and_smooth_data(
        smoother="GP",
    )
    plots.plot_fold_and_smooth_data(
        smoother="SS",
    )
    plots.plot_fold_and_all_smooth_data(
        smoothers=["GP", "SS"],
    )
    plots.plot_all_fold_data(
        inverse_y=False,
    )
