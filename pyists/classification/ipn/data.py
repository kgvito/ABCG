"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :data.py

from typing import Union, Iterable

import torch

from pyists.data.dataset import TSBaseDataset


class DatasetForIPN(TSBaseDataset):
    """Dataset class for model RNN.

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
            return_time_step: bool = True,
            return_y: bool = True,
            return_static: bool = False,
            file_type: str = "hdf5",
    ):
        super(DatasetForIPN, self).__init__(
            data=data,
            return_X_ori=False,
            return_X_pred=False,
            return_time_steps=return_time_step,
            return_y=return_y,
            return_static=return_static,
            file_type=file_type,
        )
        if not isinstance(self.data, str):  # data from array
            self.X = torch.nan_to_num(self.X)
            self.missing_mask = (~torch.isnan(self.X)).to(torch.float32)
            self.time_steps = self.time_steps.to(torch.float32).unsqueeze(-1)
            self.X, self.missing_mask, self.time_steps = (self.X.permute(0, 2, 1),
                                                          self.missing_mask.permute(0, 2, 1),
                                                          self.time_steps.permute(0, 2, 1))
            self.hold_out_mask = self.hold_out(self.missing_mask)
            self.data = torch.cat([self.X, self.missing_mask, self.time_steps, self.hold_out_mask], dim=1)

    @staticmethod
    def hold_out(mask, perc=0.2):
        """
        对于每个样本和每个通道，随机丢弃（置零）一定比例的观测数据点，
        用于构造自编码器损失的 masking。输入 mask 中非零值表示有观测的数据点，
        丢弃即将对应位置的值置为 0。

        参数:
          mask: Tensor, 形状 (B, C, T)，其中非零值表示有观测数据点
          perc: 丢弃比例，默认为 0.2，即丢弃 20% 的观测数据点

        返回:
          drop_mask: Tensor, 形状与 mask 相同，每个数据点经随机丢弃处理，其中被丢弃的位置赋值 0，其余位置保留原有 mask 值。
        """
        # 简化版本：直接对所有观测点进行随机丢弃，避免嵌套循环
        drop_mask = mask.clone()
        
        # 生成随机数，形状与mask相同
        random_vals = torch.rand_like(mask.float())
        
        # 只对有观测值的位置进行丢弃操作
        # 当random_vals < perc且mask > 0时，将对应位置置为0
        drop_condition = (random_vals < perc) & (mask > 0)
        drop_mask[drop_condition] = 0
        
        return drop_mask

    def _fetch_data_from_array(self, idx: int) -> Iterable:
        sample = [
            torch.tensor(idx),
            self.data[idx].to(torch.float32),
        ]

        if self.return_static:
            sample.append(self.static[idx].to(torch.float32))

        if self.return_y:
            # 保存原始数据以用于重构损失计算
            # self.X的形状是(B, features, T)，直接使用完整的X作为original_data
            original_data = self.X[idx]  # 使用完整的原始数据
            sample.append(original_data)
            sample.append(self.y[idx].to(torch.long))

        return sample

    def _fetch_data_from_file(self, idx: int) -> Iterable:

        if self.file_handle is None:
            self.file_handle = self._open_file_handle()

        X = torch.from_numpy(self.file_handle["X"][idx]).to(torch.float32)
        missing_mask = torch.from_numpy(self.file_handle["missing_mask"][idx]).to(torch.float32)
        time_steps = torch.from_numpy(self.file_handle["time_steps"][idx]).to(torch.float32).unsqueeze(-1)
        X = torch.nan_to_num(X)
        X, missing_mask, time_steps = (X.permute(0, 2, 1), missing_mask.permute(0, 2, 1), time_steps.permute(0, 2, 1))
        hold_out_mask = self.hold_out(missing_mask)
        data = torch.cat([X, missing_mask, time_steps, hold_out_mask], dim=1)

        sample = [
            torch.tensor(idx),
            data
        ]

        if self.return_static:
            static = torch.from_numpy(self.file_handle["static"][idx]).to(torch.float32)
            sample.append(static)

        # if the dataset has labels and is for training, then fetch it from the file
        if self.return_y:
            # 保存原始数据以用于重构损失计算
            # X的形状是(features, T)，直接使用完整的X作为original_data
            original_data = X  # 使用完整的原始数据
            sample.append(original_data)
            sample.append(torch.tensor(self.file_handle["y"][idx], dtype=torch.long))

        return sample
