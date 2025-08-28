"""
Latent ODE 模型的数据处理模块

该模块提供了用于 Latent ODE 模型的数据集类和数据处理功能，
根据原始论文实现，支持处理不规则采样的时间序列数据。
"""

from typing import Union, Iterable

import torch
import numpy as np

from pyists.data.dataset import TSBaseDataset


def variable_time_collate_fn(batch, args=None, device=torch.device("cuda"), data_type="train", uniform_sampling=False, seq_len=None):
    """
    自定义的 collate 函数，用于处理不规则时间序列数据的批处理
    
    根据原始 Latent ODE 实现，该函数需要：
    1. 合并所有样本的时间点，创建统一的时间网格
    2. 将每个样本的数据映射到统一时间网格上
    3. 正确处理缺失值和掩码
    
    Args:
        batch: 批次数据，每个元素为 (record_id, time_steps, vals, mask, labels, static)
        args: 参数配置
        device: 设备
        data_type: 数据类型
        uniform_sampling: 是否使用等距采样，如果为True则将time_steps设置为等距采样
        seq_len: 序列长度，如果提供则直接使用该值作为max_time_steps，避免遍历计算
    
    Returns:
        data_dict: 包含批处理后数据的字典
    """
    if len(batch) == 0:
        return {}
    
    D = batch[0][2].shape[1]  # 特征维度
    N = len(batch)  # 批次大小
    
    # 处理时间点：根据uniform_sampling参数决定使用等距采样还是原始时间点
    if uniform_sampling:
        # 使用等距采样：找到所有样本中的最大时间步数，创建等距时间网格
        if seq_len is not None:
            max_time_steps = seq_len
        else:
            # 从第一个样本的观测值推断seq_len（观测值的第2个维度或观测时间的长度）
            _, time_steps, vals, _, _, _ = batch[0]
            max_time_steps = len(time_steps)  # 或者 vals.shape[0]，两者应该相等
        # 创建0-1之间最大程度为seq_len的等距采样
        unique_times = torch.linspace(0, 1, max_time_steps, dtype=torch.float32)
        
        # 初始化批次数据 - 注意维度顺序：(time_steps, batch_size, features)
        batch_vals = torch.full((max_time_steps, N, D), float('nan'), dtype=torch.float32)
        batch_mask = torch.zeros(max_time_steps, N, D, dtype=torch.float32)
        
        # 对每个样本进行处理
        for i, (record_id, time_steps, vals, mask, labels, static) in enumerate(batch):
            # 获取不是nan的时间和观测值
            valid_mask = torch.any(mask > 0, dim=1)  # 至少有一个特征被观测到的时间点
            if torch.sum(valid_mask) == 0:
                # 如果所有时间步都完全缺失，跳过该样本
                continue
                
            valid_times = time_steps[valid_mask]
            valid_vals = vals[valid_mask]
            valid_obs_mask = mask[valid_mask]
            
            # 把观测时间归一化到0-1之间
            if len(valid_times) > 1 and torch.max(valid_times) > torch.min(valid_times):
                normalized_times = (valid_times - torch.min(valid_times)) / (torch.max(valid_times) - torch.min(valid_times))
            else:
                # 如果只有一个时间点或所有时间点相同，设置为0
                normalized_times = torch.zeros_like(valid_times)
            
            # 按照最近距离把每个观测时间映射到等距采样上（向量化优化版本）
            # 注意：这里直接使用valid_times而不是normalized_times，因为用户期望的是原始时间的映射
            if len(valid_times) > 0:
                # 计算所有观测时间到等距采样点的距离矩阵
                # valid_times: [n_obs], unique_times: [max_time_steps]
                # distances: [n_obs, max_time_steps]
                distances = torch.abs(valid_times.unsqueeze(1) - unique_times.unsqueeze(0))
                
                # 找到每个观测时间最近的等距采样点索引
                closest_indices = torch.argmin(distances, dim=1)  # [n_obs]
                
                # 创建有效观测的掩码
                valid_mask = valid_obs_mask > 0  # [n_obs, D]
                
                # 使用高级索引进行批量更新
                # 为每个有效观测创建索引
                obs_indices, feature_indices = torch.where(valid_mask)
                time_indices = closest_indices[obs_indices]
                
                # 批量更新观测值和掩码
                batch_vals[time_indices, i, feature_indices] = valid_vals[obs_indices, feature_indices]
                batch_mask[time_indices, i, feature_indices] = 1.0
        
        n_time_points = max_time_steps
    else:
        # 使用原始的不规则时间点
        all_time_points = []
        sample_indices = []
        
        for i, (record_id, time_steps, vals, mask, labels, static) in enumerate(batch):
            all_time_points.extend(time_steps.tolist())
            sample_indices.extend([i] * len(time_steps))
        
        # 转换为张量
        all_time_points = torch.tensor(all_time_points, dtype=torch.float32)
        sample_indices = torch.tensor(sample_indices, dtype=torch.long)
        
        # 获取唯一的时间点并排序（严格单调 + 细微偏置后再归一化）
        unique_times, inverse_indices = torch.unique(all_time_points, return_inverse=True)
        unique_times, sort_indices = torch.sort(unique_times)
        if len(unique_times) > 1:
            # 增加微小偏置避免相邻值相等
            tiny = torch.arange(len(unique_times), dtype=unique_times.dtype) * 1e-7
            ts = unique_times + tiny
            t0, t1 = ts[0], ts[-1]
            denom = (t1 - t0) if (t1 - t0) > 0 else torch.tensor(1.0, dtype=ts.dtype)
            unique_times = (ts - t0) / denom
        
        # 创建时间点到索引的映射
        time_to_new_idx = torch.zeros_like(inverse_indices)
        for i, old_idx in enumerate(sort_indices):
            time_to_new_idx[inverse_indices == old_idx] = i
        
        n_time_points = len(unique_times)
        
        # 初始化批次数据 - 注意维度顺序：(time_steps, batch_size, features)
        batch_vals = torch.zeros(n_time_points, N, D, dtype=torch.float32)
        batch_mask = torch.zeros(n_time_points, N, D, dtype=torch.float32)
        
        # 填充数据
        current_idx = 0
        for i, (record_id, time_steps, vals, mask, labels, static) in enumerate(batch):
            n_obs = len(time_steps)
            
            # 获取当前样本的时间点在统一网格中的索引
            time_indices = time_to_new_idx[current_idx:current_idx + n_obs]
            
            # 填充数据
            batch_vals[time_indices, i] = vals
            batch_mask[time_indices, i] = mask
            
            current_idx += n_obs
    
    # 收集标签
    batch_labels = None
    if batch[0][4] is not None:
        batch_labels = torch.stack([b[4] for b in batch])
    
    # 收集静态特征
    batch_static = None
    if batch[0][5] is not None:
        batch_static = torch.stack([b[5] for b in batch])
    
    # 构建数据字典 - 按照原始 Latent ODE 的格式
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


class DatasetForLatentODE(TSBaseDataset):
    """
    Latent ODE 模型的数据集类
    
    专为处理不规则采样的时间序列数据设计，按照原始论文实现。
    """

    def __init__(
            self,
            data: Union[dict, str],
            return_y: bool = True,
            return_static: bool = False,
            file_type: str = "hdf5",
            uniform_sampling: bool = False,
    ):
        super().__init__(
            data=data,
            return_X_ori=False,
            return_X_pred=False,
            return_time_steps=True,
            return_y=return_y,
            return_static=return_static,
            file_type=file_type,
        )
        self.uniform_sampling = uniform_sampling
        if not isinstance(self.data, str):  # 数组形式的数据
            # 处理缺失值
            self.missing_mask = (~torch.isnan(self.X)).to(torch.float32)
            self.X = torch.nan_to_num(self.X)

    def _fetch_data_from_array(self, idx: int) -> Iterable:
        """
        从数组中获取数据
        
        返回按照 latent_ode 格式处理的样本数据
        支持数据集的2D时间格式（每个样本独立的观测时间）
        
        根据原始 Latent ODE 论文，数据格式应为：
        - record_id: 样本ID
        - time_steps: 观测时间点，形状为 [T]，已规范化到 [0, 1]
        - vals: 观测值，形状为 [T, D]
        - mask: 掩码，形状为 [T, D]，1 表示观测到，0 表示缺失
        - labels: 样本标签
        - static: 静态特征（可选）
        """
        # 转换为 latent_ode 格式: (record_id, time_steps, vals, mask, labels, static)
        record_id = torch.tensor(idx)
        
        # 获取当前样本的数据
        sample_data = self.X[idx]  # (T, D)
        sample_mask = self.missing_mask[idx]  # (T, D)
        
        # 处理时间步
        seq_len = sample_data.shape[0]
        
        if self.uniform_sampling:
            # 强制使用等距采样
            time_steps = torch.linspace(0, 1, seq_len).to(torch.float32)
        elif hasattr(self, "time_steps") and self.time_steps is not None:
            # 使用数据集提供的时间步
            if isinstance(self.time_steps, (list, tuple)):
                time_steps = torch.tensor(self.time_steps[idx], dtype=torch.float32)
            elif len(self.time_steps.shape) == 2:  # (n_samples, n_steps)
                time_steps = torch.tensor(self.time_steps[idx], dtype=torch.float32)
            else:  # (n_steps,) - 所有样本共享相同时间步
                time_steps = torch.tensor(self.time_steps, dtype=torch.float32)
            
            # 确保时间步长度与数据长度一致
            if len(time_steps) != seq_len:
                # 如果长度不匹配，使用等间隔时间
                time_steps = torch.linspace(0, 1, seq_len).to(torch.float32)
            else:
                # 规范化到 [0, 1]
                if torch.max(time_steps) > torch.min(time_steps):
                    time_steps = (time_steps - torch.min(time_steps)) / (torch.max(time_steps) - torch.min(time_steps))
                else:
                    # 如果所有时间步相同，使用等间隔时间
                    time_steps = torch.linspace(0, 1, seq_len).to(torch.float32)
        else:
            # 如果没有提供时间步，使用等间隔时间
            time_steps = torch.linspace(0, 1, seq_len).to(torch.float32)
        
        # 获取值和掩码，确保数据类型正确
        vals = sample_data.to(torch.float32)  # (T, D)
        mask = sample_mask.to(torch.float32)  # (T, D)
        
        # 过滤掉完全缺失的时间步（所有特征都缺失的时间点）
        # 这对于 Latent ODE 很重要，因为它处理的是不规则采样数据
        valid_time_indices = torch.any(mask > 0, dim=1)  # 至少有一个特征被观测到
        
        if torch.sum(valid_time_indices) == 0:
            # 如果所有时间步都完全缺失，保留第一个时间步并设置为0
            valid_time_indices[0] = True
            vals[0] = 0.0
            mask[0] = 0.0
        
        # 只保留有效的时间步
        time_steps = time_steps[valid_time_indices]
        vals = vals[valid_time_indices]
        mask = mask[valid_time_indices]
        
        sample = [record_id, time_steps, vals, mask]
        
        if self.return_y:
            labels = self.y[idx].to(torch.long)
            sample.append(labels)
        else:
            sample.append(None)
            
        if self.return_static and hasattr(self, "static") and self.static is not None:
            sample.append(self.static[idx].to(torch.float32))
        else:
            sample.append(None)

        return sample

    def _fetch_data_from_file(self, idx: int) -> Iterable:
        """
        从文件中获取数据，使用惰性加载策略
        """
        if self.file_handle is None:
            self.file_handle = self._open_file_handle()

        X = torch.from_numpy(self.file_handle["X"][idx]).to(torch.float32)
        missing_mask = (~torch.isnan(X)).to(torch.float32)
        X = torch.nan_to_num(X)
        
        # 转换为 latent_ode 格式
        record_id = torch.tensor(idx)
        
        # 获取时间步，如果可用
        if "time_steps" in self.file_handle:
            time_steps = torch.from_numpy(self.file_handle["time_steps"][idx]).to(torch.float32)
            # 规范化时间步
            if torch.max(time_steps) > torch.min(time_steps):
                time_steps = (time_steps - torch.min(time_steps)) / (torch.max(time_steps) - torch.min(time_steps))
        else:
            # 如果没有提供时间步，使用等间隔时间
            seq_len = X.shape[0]
            time_steps = torch.linspace(0, 1, seq_len).to(torch.float32)
        
        sample = [record_id, time_steps, X, missing_mask]
        
        if self.return_y:
            labels = torch.from_numpy(self.file_handle["y"][idx]).to(torch.long)
            sample.append(labels)
        else:
            sample.append(None)
            
        if self.return_static and "static" in self.file_handle:
            static = torch.from_numpy(self.file_handle["static"][idx]).to(torch.float32)
            sample.append(static)
        else:
            sample.append(None)

        return sample
