#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Latent SDE 分类模型的数据处理模块

该模块提供了用于 Latent SDE 模型的数据集类和数据处理功能，
与 Latent ODE 保持一致的数据处理方式。
"""

import torch
from torch.utils.data import Dataset
import numpy as np


class DatasetForLatentSDE(Dataset):
    """
    Latent SDE 模型的数据集类
    
    与 Latent ODE 保持一致的数据处理方式，专为处理不规则采样的时间序列数据设计。
    """
    
    def __init__(self, data, return_y=True, file_type="array"):
        """
        初始化数据集
        
        参数:
            data: 输入数据，可以是数组或文件路径
            return_y: 是否返回标签
            file_type: 文件类型，"array" 或 "file"
        """
        super(DatasetForLatentSDE, self).__init__()
        
        self.return_y = return_y
        self.file_type = file_type
        
        if file_type == "array":
            self.data = self._fetch_data_from_array(data)
        else:
            self.data = self._fetch_data_from_file(data)
    
    def _fetch_data_from_array(self, data_dict):
        """
        从数组数据中获取数据
        
        与 Latent ODE 保持一致的数据处理方式，使用等距采样
        """
        # 处理缺失值
        X = data_dict['X']
        if np.any(np.isnan(X)):
            X = np.nan_to_num(X, nan=0.0)
        
        # 转换为torch张量
        X = torch.from_numpy(X).float()
        
        processed_data = []
        n_samples, seq_len, n_features = X.shape
        
        for i in range(n_samples):
            # 与 Latent ODE 一致：使用等距采样的时间步，规范化到 [0, 1]
            time_steps = torch.linspace(0, 1, seq_len, dtype=torch.float32)
            
            # 获取当前样本的数据和掩码
            sample_vals = X[i]  # (seq_len, features)
            sample_mask = torch.ones_like(sample_vals)  # 全1掩码，表示所有数据都被观测到
            
            # 按照 Latent ODE 的格式：(record_id, time_steps, vals, mask, labels, static)
            record_id = torch.tensor(i)
            
            # 处理静态特征
            static_features = None
            if 'static' in data_dict and data_dict['static'] is not None:
                static_features = torch.tensor(data_dict['static'][i], dtype=torch.float32)
            
            sample_data = {
                'record_id': record_id,
                'observed_tp': time_steps,  # 等距采样的时间步
                'observed_data': sample_vals,  # (seq_len, features)
                'observed_mask': sample_mask,  # (seq_len, features)
                'static': static_features  # 静态特征
            }
            
            if self.return_y and 'y' in data_dict:
                sample_data['labels'] = torch.tensor(data_dict['y'][i], dtype=torch.long)
            else:
                sample_data['labels'] = None
            
            processed_data.append(sample_data)
        
        return processed_data
    
    def _fetch_data_from_file(self, file_path):
        """
        从文件中获取数据（惰性加载）
        """
        # 简化实现，实际使用时可以扩展
        raise NotImplementedError("File loading not implemented yet")
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.data)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        
        参数:
            idx: 样本索引
        
        返回:
            按照 Latent ODE 格式的样本数据：(record_id, time_steps, vals, mask, labels, static)
        """
        sample_data = self.data[idx]
        
        # 返回 Latent ODE 格式的元组
        return (
            sample_data['record_id'],
            sample_data['observed_tp'],
            sample_data['observed_data'],
            sample_data['observed_mask'],
            sample_data['labels'],
            sample_data['static']
        )


def variable_time_collate_fn(batch, device=torch.device('cpu'), data_type="train"):
    """
    不规则时间序列的批处理函数
    
    与 Latent ODE 完全一致的数据处理方式，使用等距采样。
    
    参数:
        batch: 样本批次，每个样本是 (record_id, time_steps, vals, mask, labels, static) 格式
        device: 目标设备
        data_type: 数据类型（"train", "test", "extrap"）
    
    返回:
        处理后的批次字典，格式与 Latent ODE 完全一致
    """
    # 获取批次信息
    batch_size = len(batch)
    
    # 由于使用等距采样，所有样本的时间步都相同
    # 获取第一个样本的时间步作为统一时间网格
    unique_times = batch[0][1]  # time_steps from first sample
    n_time_points = len(unique_times)
    n_features = batch[0][2].shape[-1]  # features dimension
    
    # 初始化批次张量 - 格式：(T, N, D)
    batch_vals = torch.zeros(n_time_points, batch_size, n_features, dtype=torch.float32)
    batch_mask = torch.zeros(n_time_points, batch_size, n_features, dtype=torch.float32)
    
    # 填充数据 - 由于等距采样，直接复制即可
    for i, (record_id, time_steps, vals, mask, labels, static) in enumerate(batch):
        batch_vals[:, i, :] = vals  # (T, D) -> (T, N, D)
        batch_mask[:, i, :] = mask  # (T, D) -> (T, N, D)
    
    # 收集标签
    batch_labels = None
    if batch[0][4] is not None:
        batch_labels = torch.stack([b[4] for b in batch])
    
    # 收集静态特征
    batch_static = None
    if batch[0][5] is not None:
        batch_static = torch.stack([b[5] for b in batch])
    
    # 构建数据字典 - 完全按照 Latent ODE 的格式
    data_dict = {
        "observed_data": batch_vals.to(device),  # (T, N, D)
        "observed_tp": unique_times.to(device),  # (T,)
        "data_to_predict": batch_vals.to(device),  # (T, N, D)
        "tp_to_predict": unique_times.to(device),  # (T,)
        "observed_mask": batch_mask.to(device),  # (T, N, D)
        "mask_predicted_data": batch_mask.to(device),  # (T, N, D)
        "labels": batch_labels.to(device) if batch_labels is not None else None,  # (N,)
        "mode": data_type
    }
    
    if batch_static is not None:
        data_dict["static"] = batch_static.to(device)  # (N, static_dim)
    
    return data_dict


def create_latentsde_dataloader(data_dict, batch_size=32, shuffle=True, return_y=True, file_type="array", device=torch.device('cpu'), data_type="train"):
    """
    创建用于 Latent SDE 模型的数据加载器
    
    与 Latent ODE 保持一致的数据加载方式，使用等距采样。
    
    参数:
        data_dict: 数据字典
        batch_size: 批次大小
        shuffle: 是否打乱数据
        return_y: 是否返回标签
        file_type: 文件类型
        device: 目标设备
        data_type: 数据类型（"train", "test", "extrap"）
    
    返回:
        PyTorch DataLoader 对象
    """
    from torch.utils.data import DataLoader
    from functools import partial
    
    # 创建数据集
    dataset = DatasetForLatentSDE(data_dict, return_y=return_y, file_type=file_type)
    
    # 创建部分应用的 collate 函数，传入 data_type
    collate_fn = partial(variable_time_collate_fn, device=device, data_type=data_type)
    
    # 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        drop_last=False
    )
    
    
    return dataloader