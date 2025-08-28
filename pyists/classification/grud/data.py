"""
Dataset class for the classification model GRU-D.
"""

from typing import Union, Iterable

import numpy as np
import torch

from pyists.data.dataset.base import TSBaseDataset
from pyists.data.utils import _parse_delta_torch
from pyists.imputation.locf import locf_torch


class DatasetForGRUD(TSBaseDataset):
    """Dataset class for model GRU-D.

    Parameters
    ----------
    data :
        The dataset for model input, should be a dictionary including keys as 'X' and 'y',
        or a path string locating a data file.
        If it is a dict, X should be array-like of shape [n_samples, sequence length (n_steps), n_features],
        which is time-series data for input, can contain missing values, and y should be array-like of shape
        [n_samples], which is classification labels of X.
        If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
        key-value pairs like a dict, and it has to include keys as 'X' and 'y'.

    return_y :
        Whether to return labels in function __getitem__() if they exist in the given data. If `True`, for example,
        during training of classification models, the Dataset class will return labels in __getitem__() for model input.
        Otherwise, labels won't be included in the data returned by __getitem__(). This parameter exists because we
        need the defined Dataset class for all training/validating/testing stages. For those big datasets stored in h5
        files, they already have both X and y saved. But we don't read labels from the file for validating and testing
        with function _fetch_data_from_file(), which works for all three stages. Therefore, we need this parameter for
        distinction.

    file_type :
        The type of the given file if train_set and val_set are path strings.
    """

    def __init__(
            self,
            data: Union[dict, str],
            return_time_steps: bool = False,
            return_y: bool = True,
            return_static: bool = False,
            file_type: str = "hdf5",
    ):
        super().__init__(
            data=data,
            return_X_ori=False,
            return_X_pred=False,
            return_time_steps=return_time_steps,
            return_y=return_y,
            return_static=return_static,
            file_type=file_type,
        )
        if not isinstance(self.data, str):  # data from array
            # 保存原始数据（带有NaN值）
            self.X_ori = self.X.clone()
            
            # 计算缺失掩码
            self.missing_mask = (~torch.isnan(self.X)).to(torch.float32)
            
            if self.time_steps is None:
                self.time_steps = torch.linspace(0, 1, self.X.shape[1]).unsqueeze(0).repeat(self.X.shape[0], 1)
                
            # 计算序列长度
            self.seq_len = torch.tensor([len(~torch.isnan(t)) for t in self.time_steps])
            
            # 处理时间步
            self.time_steps = torch.nan_to_num(self.time_steps)
            
            # 计算每个特征的经验均值
            self.empirical_mean = torch.sum(self.missing_mask * self.X, dim=[0, 1]) / torch.sum(self.missing_mask, dim=[0, 1])
            # 处理可能的NaN值（如果某个特征完全缺失）
            self.empirical_mean = torch.nan_to_num(self.empirical_mean, 0)
            
            # 使用经验均值填充缺失值
            X_filled = self.X.clone()
            for i in range(self.X.shape[2]):  # 遍历每个特征
                feature_mask = self.missing_mask[:, :, i] == 0  # 找出该特征的缺失值
                X_filled[:, :, i][feature_mask] = self.empirical_mean[i]  # 用该特征的均值填充
            
            # 更新X
            self.X = X_filled
            
            # 计算时间差
            self.deltas = self.get_deltas()
            
            # 使用LOCF填充的数据（用于GRU-D模型）
            self.X_filledLOCF = locf_torch(self.X_ori)

    def get_deltas(self):
        batch_size, seq_len, n_features = self.X.shape
        deltas = torch.zeros((batch_size, seq_len, n_features), device=self.X.device)
        
        # 初始化第一个时间步的delta为0
        # 从第二个时间步开始计算
        for i in range(batch_size):
            for t in range(1, seq_len):
                # 计算基本时间差
                time_diff = self.time_steps[i, t] - self.time_steps[i, t-1]
                
                # 对每个特征应用时间差
                for j in range(n_features):
                    if self.missing_mask[i, t-1, j] > 0:  # 如果前一时间步的特征j被观测到
                        deltas[i, t, j] = time_diff
                    else:  # 如果前一时间步的特征j缺失
                        deltas[i, t, j] = time_diff + deltas[i, t-1, j]
        
        # 归一化时间差（转换为天）
        deltas = deltas / (24 * 60 * 60)
        
        return deltas

    def _fetch_data_from_array(self, idx: int) -> Iterable:
        """Fetch data according to index.

        Parameters
        ----------
        idx :
            The index to fetch the specified sample.

        Returns
        -------
        sample :
            A list contains

            index : int tensor,
                The index of the sample.

            X : tensor,
                The feature vector for model input.

            X_filledLOCF: tensor,
                The feature vector filled with last observations.

            missing_mask : tensor,
                The mask indicates all missing values in X.

            delta : tensor,
                The delta matrix contains time gaps of missing values.

            empirical_mean : tensor,
                Mean values of features.
                
            seq_len : tensor,
                The sequence length of the sample.
        """
        sample = [
            torch.tensor(idx),
            self.X[idx].to(torch.float32),
            self.X_filledLOCF[idx].to(torch.float32),
            self.missing_mask[idx].to(torch.float32),
            self.deltas[idx].to(torch.float32),
            self.empirical_mean.to(torch.float32),
            self.seq_len[idx].to(torch.long),
        ]

        if self.return_static:
            sample.append(self.static[idx].to(torch.float32))

        if self.return_y:
            sample.append(self.y[idx].to(torch.long))

        return sample

    def _fetch_data_from_file(self, idx: int) -> Iterable:
        """Fetch data with the lazy-loading strategy, i.e. only loading data from the file while requesting for samples.
        Here the opened file handle doesn't load the entire dataset into RAM but only load the currently accessed slice.

        Parameters
        ----------
        idx :
            The index of the sample to be return.

        Returns
        -------
        sample :
            The collated data sample, a list including all necessary sample info.
        """

        if self.file_handle is None:
            self.file_handle = self._open_file_handle()

        X = torch.from_numpy(self.file_handle["X"][idx]).to(torch.float32)
        X_ori = X.clone()  # 保存原始数据
        missing_mask = (~torch.isnan(X)).to(torch.float32)
        seq_len = torch.tensor([len(~torch.isnan(t)) for t in X])
        
        # 计算经验均值
        empirical_mean = torch.sum(missing_mask * X, dim=0) / torch.sum(missing_mask, dim=0)
        empirical_mean = torch.nan_to_num(empirical_mean, 0)
        
        # 使用经验均值填充
        for i in range(X.shape[1]):  # 遍历每个特征
            feature_mask = missing_mask[:, i] == 0  # 找出该特征的缺失值
            X[feature_mask, i] = empirical_mean[i]  # 用该特征的均值填充
        
        # 使用LOCF填充
        X_filledLOCF = locf_torch(X_ori)
        
        # 计算时间差
        deltas = _parse_delta_torch(missing_mask)

        sample = [
            torch.tensor(idx),
            X,
            X_filledLOCF,
            missing_mask,
            deltas,
            empirical_mean,
            seq_len,
        ]

        if self.return_static:
            static = torch.from_numpy(self.file_handle["static"][idx]).to(torch.float32)
            sample.append(static)

        if self.return_y:
            sample.append(torch.tensor(self.file_handle["y"][idx], dtype=torch.long))

        return sample
