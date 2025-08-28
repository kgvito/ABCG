"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :data.py

from typing import Union, Iterable

import torch

from pyists.data import parse_delta
from pyists.data.dataset import TSBaseDataset


def apply_uniform_sampling(time_steps, X, missing_mask):
    """
    将不规则时间序列数据映射到等距采样网格上
    
    参考latentode的variable_time_collate_fn方法实现：
    1. 获取每一个不是nan的值
    2. 将每个time_steps归一化到0-1之间
    3. 根据距离映射到等距采样上
    4. 等距采样上没有值的设置为nan
    
    Args:
        time_steps: 原始时间步，形状为 [T]
        X: 观测值，形状为 [T, D]
        missing_mask: 缺失值掩码，形状为 [T, D]，1表示观测到，0表示缺失
    
    Returns:
        uniform_time_steps: 等距采样的时间步，形状为 [T]
        uniform_X: 映射到等距采样的观测值，形状为 [T, D]
        uniform_mask: 映射到等距采样的掩码，形状为 [T, D]
    """
    seq_len = len(time_steps)
    n_features = X.shape[1]
    
    # 创建等距采样时间网格
    uniform_time_steps = torch.linspace(0, 1, seq_len, dtype=torch.float32)
    
    # 初始化输出数组
    uniform_X = torch.zeros((seq_len, n_features), dtype=torch.float32)  # 使用0而不是nan
    uniform_mask = torch.zeros(seq_len, n_features, dtype=torch.float32)
    
    # 获取有效的观测点（至少有一个特征被观测到的时间点）
    valid_mask = torch.any(missing_mask > 0, dim=1)
    if torch.sum(valid_mask) == 0:
        # 如果所有时间步都完全缺失，返回全nan的等距采样
        return uniform_time_steps, uniform_X, uniform_mask
    
    valid_times = time_steps[valid_mask]
    valid_X = X[valid_mask]
    valid_obs_mask = missing_mask[valid_mask]
    
    # 将观测时间归一化到0-1之间
    if len(valid_times) > 1 and torch.max(valid_times) > torch.min(valid_times):
        normalized_times = (valid_times - torch.min(valid_times)) / (torch.max(valid_times) - torch.min(valid_times))
    else:
        # 如果只有一个时间点或所有时间点相同，设置为0
        normalized_times = torch.zeros_like(valid_times)
    
    # 按照最近距离将每个观测时间映射到等距采样上
    if len(normalized_times) > 0:
        # 计算所有观测时间到等距采样点的距离矩阵
        # normalized_times: [n_obs], uniform_time_steps: [seq_len]
        # distances: [n_obs, seq_len]
        distances = torch.abs(normalized_times.unsqueeze(1) - uniform_time_steps.unsqueeze(0))
        
        # 找到每个观测时间最近的等距采样点索引
        closest_indices = torch.argmin(distances, dim=1)  # [n_obs]
        
        # 创建有效观测的掩码
        valid_feature_mask = valid_obs_mask > 0  # [n_obs, D]
        
        # 使用高级索引进行批量更新
        # 为每个有效观测创建索引
        obs_indices, feature_indices = torch.where(valid_feature_mask)
        time_indices = closest_indices[obs_indices]
        
        # 批量更新观测值和掩码
        uniform_X[time_indices, feature_indices] = valid_X[obs_indices, feature_indices]
        uniform_mask[time_indices, feature_indices] = 1.0
    
    return uniform_time_steps, uniform_X, uniform_mask


class DatasetForIVPVAE(TSBaseDataset):

    def __init__(
            self,
            data: Union[dict, str],
            return_time_step: bool = True,
            return_y: bool = True,
            return_static: bool = False,
            file_type: str = "hdf5",
            uniform_sampling: bool = False,
    ):
        super(DatasetForIVPVAE, self).__init__(
            data=data,
            return_X_ori=False,
            return_X_pred=False,
            return_time_steps=return_time_step,
            return_y=return_y,
            return_static=return_static,
            file_type=file_type,
        )
        self.uniform_sampling = uniform_sampling
        if not isinstance(self.data, str):  # data from array
            self.X = torch.nan_to_num(self.X)
            self.missing_mask = (~torch.isnan(self.X)).to(torch.float32)
            

    def _fetch_data_from_array(self, idx: int) -> Iterable:
        X = self.X[idx].to(torch.float32)
        time_steps = self.time_steps[idx].to(torch.float32)
        missing_mask = self.missing_mask[idx].to(torch.float32)
        
        # 如果启用uniform_sampling，则应用等距采样处理
        if self.uniform_sampling:
            time_steps, X, missing_mask = apply_uniform_sampling(time_steps, X, missing_mask)
        
        sample = [
            torch.tensor(idx),
            X,
            time_steps,
            missing_mask,
        ]

        if self.return_static:
            sample.append(self.static[idx].to(torch.float32))

        if self.return_y:
            sample.append(self.y[idx].to(torch.long))

        return sample

    def _fetch_data_from_file(self, idx: int) -> Iterable:

        if self.file_handle is None:
            self.file_handle = self._open_file_handle()

        X = torch.from_numpy(self.file_handle["X"][idx]).to(torch.float32)
        time_steps = torch.from_numpy(self.file_handle["time_steps"][idx]).to(torch.float32)
        X = torch.nan_to_num(X)
        missing_mask = (~torch.isnan(X)).to(torch.float32)
        
        # 如果启用uniform_sampling，则应用等距采样处理
        if self.uniform_sampling:
            time_steps, X, missing_mask = apply_uniform_sampling(time_steps, X, missing_mask)

        sample = [
            torch.tensor(idx),
            X,
            time_steps,
            missing_mask,
        ]

        if self.return_static:
            sample.append(torch.from_numpy(self.file_handle["static"][idx]).to(torch.float32))

        # if the dataset has labels and is for training, then fetch it from the file
        if self.return_y:
            sample.append(torch.tensor(self.file_handle["y"][idx], dtype=torch.long))

        return sample
