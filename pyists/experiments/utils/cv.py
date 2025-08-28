"""

"""

import os

import numpy as np
import pandas as pd

from pyists.utils.random import set_random_seed
from pyists.utils.metrics.error import calc_imputation_metrics


# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :cv.py


def cross_validation_classification(
    func, args=None, seeds: list = None, mode: str = "compare", **kwargs
):
    if seeds is None:
        # seeds = [3]
        seeds = [i for i in range(5)]

    acc_list, precision_list, recall_list, f1_list, roc_auc_list, pr_auc_list = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    spend_time_list, params_list, flops_list = [], [], []
    for seed in seeds:
        set_random_seed(seed)
        args.seed = seed

        result, params, flops, spend_time = func(args=args, seed=seed, **kwargs)
        # If classification, then ACC, P, R, F1, ROC_AUC, PR_AUC
        acc_list.append(result["accuracy"])
        precision_list.append(result["precision"])
        recall_list.append(result["recall"])
        f1_list.append(result["f1"])
        pr_auc_list.append(result["pr_auc"])
        roc_auc_list.append(result["roc_auc"])
        spend_time_list.append(spend_time)
        if params is not None:
            params_list.append(params)
        if flops is not None:
            flops_list.append(flops)

    # Calculate mean and standard deviation
    acc_mean = np.mean(acc_list)
    precision_mean = np.mean(precision_list)
    recall_mean = np.mean(recall_list)
    f1_mean = np.mean(f1_list)
    roc_auc_mean = np.mean(roc_auc_list)
    pr_auc_mean = np.mean(pr_auc_list)

    acc_std = np.std(acc_list)
    precision_std = np.std(precision_list)
    recall_std = np.std(recall_list)
    f1_std = np.std(f1_list)
    roc_auc_std = np.std(roc_auc_list)
    pr_auc_std = np.std(pr_auc_list)

    spend_time_mean = np.mean(spend_time_list)
    spend_time_std = np.std(spend_time_list)

    if len(params_list) == 0:
        params_mean = 0.0
        params_std = 0.0
    else:
        params_mean = np.mean(params_list)
        params_std = np.std(params_list)

    if len(flops_list) == 0:
        flops_mean = 0.0
        flops_std = 0.0
    else:
        flops_mean = np.mean(flops_list)
        flops_std = np.std(flops_list)

    # Save mean and standard deviation in pd.DataFrame and return, classification two columns, mean and standard deviation, horizontal respectively ACC, P, R, F1, ROC_AUC, PR_AUC
    df = pd.DataFrame(
        {
            "Accuracy(%)": [acc_mean, acc_std],
            "Precision(%)": [precision_mean, precision_std],
            "Recall(%)": [recall_mean, recall_std],
            "F1-score(%)": [f1_mean, f1_std],
            "ROC_AUC(%)": [roc_auc_mean, roc_auc_std],
            "PR_AUC(%)": [pr_auc_mean, pr_auc_std],
            "Test Time(s)": [spend_time_mean, spend_time_std],
            "Params(M)": [params_mean, params_std],
            "FLOPs(M)": [flops_mean, flops_std],
        },
        index=["mean", "std"],
    )

    # Save results to csv file

    os.makedirs(args.saving_path, exist_ok=True)
    if mode == "compare":
        save_path = str(os.path.join(args.saving_path, "results.csv"))
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path)
    elif mode == "ablation":
        save_path = str(
            os.path.join(
                save_path,
                f"{kwargs['ablation_name']}_{kwargs['ablation_value']}",
                "results.csv",
            )
        )
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path)
    else:
        assert False, "mode must be compare or ablation"
    return df


def cross_validation_imputation(
    func, args=None, seeds: list = None, mode: str = "compare", **kwargs
):
    if seeds is None:
        seeds = [i for i in range(5)]

    metric_names = [
        "MSE",
        "MAE",
        "RMSE",
        "MRE",
        "Quantile_Loss",
        "Quantile_CRPS",
        "Quantile_CRPS_Sum",
    ]
    metrics_lists = {name: [] for name in metric_names}
    spend_time_list, params_list, flops_list = [], [], []
    for seed in seeds:
        set_random_seed(seed)
        args.seed = seed

        result, params, flops, spend_time = func(args=args, seed=seed, **kwargs)
        # result may be raw outputs or a dict; if only outputs given previously, compute metrics here
        if isinstance(result, dict) and all(k in result for k in ["mse", "mae"]) :
            metrics_dict = result
        else:
            # fallback: expect result contains key 'outputs' and TEST_SET is not available here,
            # so we assume func already returns a dict with imputation outputs and targets in result.
            # If not available, skip; but our exp mains will be updated to return full metrics.
            metrics_dict = result
        metrics_lists["MSE"].append(metrics_dict.get("mse", np.nan))
        metrics_lists["MAE"].append(metrics_dict.get("mae", np.nan))
        metrics_lists["RMSE"].append(metrics_dict.get("rmse", np.nan))
        metrics_lists["MRE"].append(metrics_dict.get("mre", np.nan))
        metrics_lists["Quantile_Loss"].append(metrics_dict.get("quantile_loss", np.nan))
        metrics_lists["Quantile_CRPS"].append(metrics_dict.get("quantile_crps", np.nan))
        metrics_lists["Quantile_CRPS_Sum"].append(metrics_dict.get("quantile_crps_sum", np.nan))
        spend_time_list.append(spend_time)
        if params is not None:
            params_list.append(params)
        if flops is not None:
            flops_list.append(flops)

    import numpy as _np

    means = {name: _np.nanmean(metrics_lists[name]) for name in metric_names}
    stds = {name: _np.nanstd(metrics_lists[name]) for name in metric_names}
    spend_time_mean, spend_time_std = _np.mean(spend_time_list), _np.std(
        spend_time_list
    )
    params_mean = 0.0 if len(params_list) == 0 else _np.mean(params_list)
    params_std = 0.0 if len(params_list) == 0 else _np.std(params_list)
    flops_mean = 0.0 if len(flops_list) == 0 else _np.mean(flops_list)
    flops_std = 0.0 if len(flops_list) == 0 else _np.std(flops_list)

    df = pd.DataFrame({
        "MSE": [means["MSE"], stds["MSE"]],
        "MAE": [means["MAE"], stds["MAE"]],
        "RMSE": [means["RMSE"], stds["RMSE"]],
        "MRE": [means["MRE"], stds["MRE"]],
        "Quantile_Loss": [means["Quantile_Loss"], stds["Quantile_Loss"]],
        "Quantile_CRPS": [means["Quantile_CRPS"], stds["Quantile_CRPS"]],
        "Quantile_CRPS_Sum": [means["Quantile_CRPS_Sum"], stds["Quantile_CRPS_Sum"]],
        "Test Time(s)": [spend_time_mean, spend_time_std],
        "Params(M)": [params_mean, params_std],
        "FLOPs(M)": [flops_mean, flops_std],
    }, index=["mean", "std"])

    os.makedirs(args.saving_path, exist_ok=True)
    if mode == "compare":
        save_path = str(os.path.join(args.saving_path, "results.csv"))
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path)
    elif mode == "ablation":
        save_path = str(
            os.path.join(
                save_path,
                f"{kwargs['ablation_name']}_{kwargs['ablation_value']}",
                "results.csv",
            )
        )
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path)
    else:
        assert False, "mode must be compare or ablation"
    return df


def cross_validation_forecasting(
    func, args=None, seeds: list = None, mode: str = "compare", **kwargs
):
    if seeds is None:
        seeds = [i for i in range(5)]

    metric_names = [
        "MSE",
        "MAE",
        "RMSE",
        "MRE",
        "Quantile_Loss",
        "Quantile_CRPS",
        "Quantile_CRPS_Sum",
    ]
    metrics_lists = {name: [] for name in metric_names}
    spend_time_list, params_list, flops_list = [], [], []
    for seed in seeds:
        set_random_seed(seed)
        args.seed = seed

        result, params, flops, spend_time = func(args=args, seed=seed, **kwargs)
        if isinstance(result, dict) and all(k in result for k in ["mse", "mae"]) :
            metrics_dict = result
        else:
            metrics_dict = result
        metrics_lists["MSE"].append(metrics_dict.get("mse", np.nan))
        metrics_lists["MAE"].append(metrics_dict.get("mae", np.nan))
        metrics_lists["RMSE"].append(metrics_dict.get("rmse", np.nan))
        metrics_lists["MRE"].append(metrics_dict.get("mre", np.nan))
        metrics_lists["Quantile_Loss"].append(metrics_dict.get("quantile_loss", np.nan))
        metrics_lists["Quantile_CRPS"].append(metrics_dict.get("quantile_crps", np.nan))
        metrics_lists["Quantile_CRPS_Sum"].append(metrics_dict.get("quantile_crps_sum", np.nan))
        spend_time_list.append(spend_time)
        if params is not None:
            params_list.append(params)
        if flops is not None:
            flops_list.append(flops)

    import numpy as _np

    means = {name: _np.nanmean(metrics_lists[name]) for name in metric_names}
    stds = {name: _np.nanstd(metrics_lists[name]) for name in metric_names}
    spend_time_mean, spend_time_std = _np.mean(spend_time_list), _np.std(
        spend_time_list
    )
    params_mean = 0.0 if len(params_list) == 0 else _np.mean(params_list)
    params_std = 0.0 if len(params_list) == 0 else _np.std(params_list)
    flops_mean = 0.0 if len(flops_list) == 0 else _np.mean(flops_list)
    flops_std = 0.0 if len(flops_list) == 0 else _np.std(flops_list)

    df = pd.DataFrame({
        "MSE": [means["MSE"], stds["MSE"]],
        "MAE": [means["MAE"], stds["MAE"]],
        "RMSE": [means["RMSE"], stds["RMSE"]],
        "MRE": [means["MRE"], stds["MRE"]],
        "Quantile_Loss": [means["Quantile_Loss"], stds["Quantile_Loss"]],
        "Quantile_CRPS": [means["Quantile_CRPS"], stds["Quantile_CRPS"]],
        "Quantile_CRPS_Sum": [means["Quantile_CRPS_Sum"], stds["Quantile_CRPS_Sum"]],
        "Test Time(s)": [spend_time_mean, spend_time_std],
        "Params(M)": [params_mean, params_std],
        "FLOPs(M)": [flops_mean, flops_std],
    }, index=["mean", "std"])

    os.makedirs(args.saving_path, exist_ok=True)
    if mode == "compare":
        save_path = str(os.path.join(args.saving_path, "results.csv"))
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path)
    elif mode == "ablation":
        save_path = str(
            os.path.join(
                save_path,
                f"{kwargs['ablation_name']}_{kwargs['ablation_value']}",
                "results.csv",
            )
        )
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path)
    else:
        assert False, "mode must be compare or ablation"
    return df
