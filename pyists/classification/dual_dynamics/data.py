"""DatasetForDualDynamics class provides data preprocessing for the DualDynamics model."""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :data.py

from typing import Union, Iterable
import torch
import torchcde
import traceback

from pyists.data.dataset import TSBaseDataset


def apply_uniform_sampling(time_steps, X, missing_mask):
    """
    将不规则时间序列数据映射到等距采样网格上
    
    实现步骤：
    1. 根据mask找到不为nan的值
    2. 将每个样本的时间t归一化到0-1之间
    3. 根据t和0-1的等距采样之间的距离将X平铺到等距采样上
    4. 没有值的地方设置为nan
    5. 最后将nan填充为0，并生成01矩阵作为mask
    
    Args:
        time_steps: 原始时间步，形状为 [T]
        X: 观测值，形状为 [T, D]
        missing_mask: 缺失值掩码，形状为 [T, D]，1表示观测到，0表示缺失
    
    Returns:
        uniform_time_steps: 等距采样的时间步，形状为 [T]，范围0-1
        uniform_X: 映射到等距采样的观测值，形状为 [T, D]，nan填充为0
        uniform_mask: 映射到等距采样的掩码，形状为 [T, D]，1表示有值，0表示原来是nan
    """
    seq_len = len(time_steps)
    n_features = X.shape[1]
    
    # 创建等距采样时间网格 (0到1之间)
    uniform_time_steps = torch.linspace(0, 1, seq_len, dtype=torch.float32)
    
    # 初始化输出数组，先用nan填充
    uniform_X = torch.full((seq_len, n_features), float('nan'), dtype=torch.float32)
    
    # 步骤1: 根据mask找到不为nan的值
    # missing_mask中1表示观测到，0表示缺失
    valid_obs_mask = missing_mask > 0  # [T, D]
    
    # 找到至少有一个特征被观测到的时间点
    valid_time_mask = torch.any(valid_obs_mask, dim=1)  # [T]
    
    if torch.sum(valid_time_mask) == 0:
        # 如果所有时间步都完全缺失，返回全0的等距采样
        uniform_X = torch.nan_to_num(uniform_X, nan=0.0)
        uniform_mask = torch.zeros(seq_len, n_features, dtype=torch.float32)
        return uniform_time_steps, uniform_X, uniform_mask
    
    # 获取有效的时间点和对应的数据
    valid_times = time_steps[valid_time_mask]  # [n_valid_times]
    valid_X = X[valid_time_mask]  # [n_valid_times, D]
    valid_obs_mask_subset = valid_obs_mask[valid_time_mask]  # [n_valid_times, D]
    
    # 步骤2: 将时间归一化到0-1之间
    if len(valid_times) > 1:
        time_min = torch.min(valid_times)
        time_max = torch.max(valid_times)
        if time_max > time_min:
            # 归一化到0-1
            normalized_times = (valid_times - time_min) / (time_max - time_min)
        else:
            # 所有时间点相同，设置为0.5
            normalized_times = torch.full_like(valid_times, 0.5)
    else:
        # 只有一个时间点，设置为0.5
        normalized_times = torch.full_like(valid_times, 0.5)
    
    # 步骤3: 根据距离将X平铺到等距采样上
    for i, norm_time in enumerate(normalized_times):
        # 计算当前观测时间到所有等距采样点的距离
        distances = torch.abs(uniform_time_steps - norm_time)
        # 找到最近的等距采样点
        closest_idx = torch.argmin(distances)
        
        # 将有效观测值映射到最近的等距采样点
        for j in range(n_features):
            if valid_obs_mask_subset[i, j] > 0:  # 如果该特征在该时间点被观测到
                uniform_X[closest_idx, j] = valid_X[i, j]
    
    # 步骤4和5: 处理nan值并生成mask
    # 创建mask：1表示有值（原来不是nan），0表示没有值（原来是nan或映射后仍为nan）
    uniform_mask = (~torch.isnan(uniform_X)).to(torch.float32)
    
    # 将nan填充为0
    uniform_X = torch.nan_to_num(uniform_X, nan=0.0)
    
    return uniform_time_steps, uniform_X, uniform_mask


class DatasetForDualDynamics(TSBaseDataset):
    """
    Dataset class for DualDynamics model.
    在初始化时完成所有数据预处理，包括特征归一化、缺失值处理、uniform_sampling和样条插值系数计算。
    _fetch_data_from_array方法只负责按索引返回预处理好的数据。
    """

    def __init__(
            self,
            data: Union[dict, str],
            return_time_step: bool = True,
            return_y: bool = True,
            return_static: bool = True,
            file_type: str = "hdf5",
            uniform_sampling: bool = False,
    ):
        super(DatasetForDualDynamics, self).__init__(
            data=data,
            return_X_ori=False,
            return_X_pred=False,
            return_time_steps=return_time_step,
            return_static=return_static,
            return_y=return_y,
            file_type=file_type,
        )
        
        self.uniform_sampling = uniform_sampling
        
        # 检查GPU可用性
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 第一步：处理所有数据预处理
        self._preprocess_all_data()
        
        if self.return_static:
                self.static = torch.tensor(self.static, dtype=torch.float32)
        

    def _preprocess_all_data(self):
        """
        在初始化时完成所有数据预处理，包括：
        1. 创建缺失值掩码
        2. 处理NaN值
        3. 应用uniform_sampling（如果启用）
        4. 特征归一化
        5. 计算最终索引
        6. 计算样条插值系数
        """
        batch_size, seq_len, n_features = self.X.shape
        
        # 1. 创建缺失值掩码
        self.missing_mask = (~torch.isnan(self.X)).to(torch.float32)
        
        # 2. 处理NaN值
        self.X = torch.nan_to_num(self.X, nan=0.0, posinf=0.0, neginf=0.0)
        self.time_steps = torch.nan_to_num(self.time_steps, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 3. 应用uniform_sampling（如果启用）
        if self.uniform_sampling:
            print("正在应用uniform_sampling预处理...")
            self._apply_uniform_sampling_to_all_samples()
        
        # 4. 特征归一化（按每个样本分别进行均值标准差归一化）
        X_mean = self.X.mean(dim=1, keepdim=True)  # [B, 1, D]
        X_std = self.X.std(dim=1, keepdim=True)  # [B, 1, D]
        # 确保标准差不会太小，避免数值不稳定
        X_std = torch.clamp(X_std, min=1e-4)
        self.X = (self.X - X_mean) / X_std  # [B, T, D]
        
        # 裁剪极值以防止数值不稳定
        self.X = torch.clamp(self.X, -10, 10)
        
        # 5. 计算每个序列的最终有效索引
        if self.uniform_sampling:
            # uniform_sampling后，所有时间步都是有效的
            self.final_indices = torch.tensor([seq_len - 1] * batch_size, dtype=torch.long)
        else:
            # 原始数据，计算每个样本的有效长度
            self.final_indices = torch.tensor([seq_len - 1] * batch_size, dtype=torch.long)
        
        # 6. 计算样条插值系数
        self._compute_all_coefficients()

    def _apply_uniform_sampling_to_all_samples(self):
        """
        对所有样本应用uniform_sampling预处理
        """
        batch_size, seq_len, n_features = self.X.shape
        
        # 创建统一的等距时间网格（0-1之间）
        uniform_time_grid = torch.linspace(0, 1, seq_len, dtype=torch.float32)
        
        # 为所有样本创建新的存储空间
        new_X = torch.zeros(batch_size, seq_len, n_features, dtype=self.X.dtype)
        new_missing_mask = torch.zeros(batch_size, seq_len, n_features, dtype=self.missing_mask.dtype)
        
        # 对每个样本应用uniform_sampling
        for i in range(batch_size):
            time_steps = self.time_steps[i]
            X = self.X[i]
            missing_mask = self.missing_mask[i]
            
            # 应用uniform_sampling
            uniform_time_steps, uniform_X, uniform_mask = apply_uniform_sampling(
                time_steps, X, missing_mask
            )
            
            # 存储处理后的数据
            new_X[i] = uniform_X
            new_missing_mask[i] = uniform_mask
        
        # 更新数据
        self.X = new_X
        self.missing_mask = new_missing_mask
        
        # 为所有样本创建统一的时间步矩阵
        self.time_steps = uniform_time_grid.unsqueeze(0).repeat(batch_size, 1)

    def _compute_all_coefficients(self):
        """
        为所有样本计算样条插值系数
        """
        batch_size, seq_len, n_features = self.X.shape
        
        # 将时间步信息与特征矩阵连接，便于CDE处理
        X_with_time = torch.cat([self.X, self.time_steps.unsqueeze(2)], dim=-1)  # [B, T, D+1]
        
        # 创建均匀分布的时间点
        self.times = torch.linspace(0, seq_len - 1, seq_len, dtype=torch.float32)
        
        # 计算样条插值系数
        try:
            X_with_time = X_with_time.to(self.device)
            times = self.times.to(self.device)
            
            # 使用hermite_cubic_coefficients_with_backward_differences计算系数
            coeffs = torchcde.hermite_cubic_coefficients_with_backward_differences(X_with_time, times)
            
            # 将结果移回CPU
            self.coeffs = coeffs.cpu()
            self.times = times.cpu()
            
        except Exception as e:
            try:
                X_with_time = X_with_time.cpu()
                times = self.times.cpu()
                
                # 尝试使用hermite_cubic_coefficients_with_backward_differences
                coeffs = torchcde.hermite_cubic_coefficients_with_backward_differences(X_with_time, times)
                self.coeffs = coeffs
                
            except Exception as e2:
                print(f"hermite系数计算失败: {str(e2)}，尝试natural_cubic_spline_coeffs")
                try:
                    coeffs = torchcde.natural_cubic_spline_coeffs(X_with_time, times)
                    self.coeffs = coeffs
                except Exception as e3:
                    print(f"natural_cubic_spline系数计算失败: {str(e3)}，尝试线性插值")
                    try:
                        coeffs = torchcde.linear_interpolation_coeffs(X_with_time)
                        self.coeffs = coeffs
                        
                    except Exception as e4:
                        print(f"所有插值方法均失败: {str(e4)}，使用原始数据作为系数")
                        self.coeffs = X_with_time
                        
        # 确保times和coeffs的第一个维度匹配
        if self.coeffs.shape[1] != len(self.times):
            self.times = torch.linspace(0, self.coeffs.shape[1] - 1, self.coeffs.shape[1], dtype=torch.float32)

    def _fetch_data_from_array(self, idx: int) -> Iterable:
        """
        从预处理好的数据中按索引获取样本
        所有数据处理已在初始化时完成，这里只负责返回数据
        """
        # 直接获取预处理好的数据
        sample = [
            torch.tensor(idx, dtype=torch.long),
            self.times.clone(),
            self.X[idx].clone(),
            self.coeffs[idx].clone(),
            self.final_indices[idx].clone(),
        ]
        
        if self.return_static:
            sample.append(self.static[idx].clone())
        
        # 如果需要标签
        if self.return_y and hasattr(self, 'y') and idx < len(self.y):
            sample.append(self.y[idx].clone())
        
        return sample

    def _fetch_data_from_file(self, idx: int) -> Iterable:
        """
        从文件中获取数据样本（与_fetch_data_from_array相同的逻辑）
        """
        return self._fetch_data_from_array(idx)
