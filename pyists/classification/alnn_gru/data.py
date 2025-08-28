"""
Dataset class for the classification model ALNN-GRU.
"""

from typing import Union, Iterable

import numpy as np
import torch

from pyists.data.dataset.base import TSBaseDataset
from pyists.data.utils import _parse_delta_torch
from pyists.imputation.locf import locf_torch


class DatasetForALNN_GRU(TSBaseDataset):
    """Dataset class for model ALNN-GRU.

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
            
            # 处理时间步
            if self.time_steps is not None:
                self.timestamps = self.time_steps.clone()
                # 将时间步的NaN值替换为0
                self.timestamps = torch.nan_to_num(self.timestamps)
            else:
                # 如果没有提供时间步，则使用等间隔时间步
                batch_size, seq_len, n_features = self.X.shape
                self.timestamps = torch.zeros((batch_size, seq_len), device=self.X.device)
                for i in range(seq_len):
                    self.timestamps[:, i] = i
            
            # 计算时间差
            self.deltas = self.get_deltas()
            
            # 使用经验均值填充缺失值
            self.empirical_mean = torch.nanmean(self.X, dim=[0, 1])
            self.empirical_mean = torch.nan_to_num(self.empirical_mean, 0)
            
            X_filled = self.X.clone()
            for i in range(self.X.shape[2]):  # 遍历每个特征
                feature_mask = self.missing_mask[:, :, i] == 0  # 找出该特征的缺失值
                X_filled[:, :, i][feature_mask] = self.empirical_mean[i]  # 用该特征的均值填充
            
            # 更新X
            self.X = X_filled

    def get_deltas(self):
        """Calculate delta time for each feature at each time step.
        
        Returns
        -------
        torch.Tensor
            Delta time tensor.
        """
        batch_size, seq_len, n_features = self.X.shape
        deltas = torch.zeros((batch_size, seq_len, n_features), device=self.X.device)
        
        # 计算时间差 (batch_size, seq_len-1)
        time_diffs = self.timestamps[:, 1:] - self.timestamps[:, :-1]
        # 扩展到所有特征维度 (batch_size, seq_len-1, n_features)
        time_diffs = time_diffs.unsqueeze(-1).expand(-1, -1, n_features)
        
        # 向量化计算deltas
        for t in range(1, seq_len):
            # 当前时间步的基础时间差
            base_time_diff = time_diffs[:, t-1, :]
            
            # 如果前一时间步被观测到，使用基础时间差
            # 如果前一时间步缺失，累加前一时间步的delta
            observed_mask = self.missing_mask[:, t-1, :] > 0
            deltas[:, t, :] = torch.where(
                observed_mask,
                base_time_diff,
                base_time_diff + deltas[:, t-1, :]
            )
        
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

            timestamps : tensor,
                The timestamps for each observation.

            missing_mask : tensor,
                The mask indicates all missing values in X.

            deltas : tensor,
                The delta matrix contains time gaps of missing values.

            static : tensor (optional),
                Static features if available.

            y : tensor (optional),
                Labels if return_y is True.
        """
        sample = [
            torch.tensor(idx),
            self.X[idx].to(torch.float32),
            self.timestamps[idx].to(torch.float32),
            self.missing_mask[idx].to(torch.float32),
            self.deltas[idx].to(torch.float32),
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
        missing_mask = (~torch.isnan(X)).to(torch.float32)
        
        # 处理时间步
        if "time_steps" in self.file_handle:
            timestamps = torch.from_numpy(self.file_handle["time_steps"][idx]).to(torch.float32)
            timestamps = torch.nan_to_num(timestamps)
        else:
            # 如果没有提供时间步，则使用等间隔时间步
            seq_len, n_features = X.shape
            timestamps = torch.zeros((seq_len, n_features), device=X.device)
            for i in range(seq_len):
                timestamps[i, :] = i
        
        # 计算时间差
        deltas = torch.zeros_like(X)
        for t in range(1, X.shape[0]):
            for j in range(X.shape[1]):
                time_diff = timestamps[t, j] - timestamps[t-1, j]
                if missing_mask[t-1, j] > 0:
                    deltas[t, j] = time_diff
                else:
                    deltas[t, j] = time_diff + deltas[t-1, j]
        
        # 使用均值填充
        empirical_mean = torch.nanmean(X, dim=0)
        empirical_mean = torch.nan_to_num(empirical_mean, 0)
        
        for i in range(X.shape[1]):
            feature_mask = missing_mask[:, i] == 0
            X[feature_mask, i] = empirical_mean[i]

        sample = [
            torch.tensor(idx),
            X,
            timestamps,
            missing_mask,
            deltas,
        ]

        if self.return_static and "static" in self.file_handle:
            static = torch.from_numpy(self.file_handle["static"][idx]).to(torch.float32)
            sample.append(static)

        if self.return_y and "y" in self.file_handle:
            sample.append(torch.tensor(self.file_handle["y"][idx], dtype=torch.long))

        return sample