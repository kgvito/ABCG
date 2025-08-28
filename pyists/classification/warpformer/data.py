"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :data.py

from typing import Union, Iterable

import numpy as np
import pandas as pd
import torch

from pyists.data.dataset import TSBaseDataset


def normalize(P_tensor, mf, stdf):
    """ Normalize time series variables. Missing ones are set to zero after normalization. """
    P_tensor = np.array(P_tensor)
    N, T, F = P_tensor.shape
    Pf = P_tensor.transpose((2, 0, 1)).reshape(F, -1)
    for f in range(F):
        Pf[f] = (Pf[f] - mf[f]) / (stdf[f] + 1e-18)
    Pnorm_tensor = Pf.reshape((F, N, T)).transpose((1, 2, 0))
    return Pnorm_tensor


def getStats(P_tensor):
    P_tensor = np.array(P_tensor)
    N, T, F = P_tensor.shape
    Pf = P_tensor.transpose((2, 0, 1)).reshape(F, -1)
    mf = np.zeros((F, 1))
    stdf = np.ones((F, 1))
    eps = 1e-7
    for f in range(F):
        vals_f = Pf[f, :]
        vals_f = vals_f[vals_f > 0]
        if len(vals_f) > 0:
            mf[f] = np.mean(vals_f)
            tmp_std = np.std(vals_f)
            stdf[f] = np.max([tmp_std, eps])
    return mf, stdf


def tensorize_normalize(P_tensor):
    mf, stdf = getStats(P_tensor)
    P_tensor = normalize(P_tensor, mf, stdf)
    return P_tensor


class DatasetForWarpFormer(TSBaseDataset):

    def __init__(
            self,
            data: Union[dict, str],
            return_time_step: bool = True,
            return_y: bool = True,
            file_type: str = "hdf5",
            return_static: bool = False,
    ):
        super().__init__(
            data=data,
            return_X_ori=False,
            return_X_pred=False,
            return_time_steps=return_time_step,
            return_y=return_y,
            file_type=file_type,
            return_static=return_static,
        )
        if not isinstance(self.data, str):  # data from array
            self.seq_len = torch.tensor([len(~torch.isnan(t)) for t in self.time_steps])
            self.missing_mask = (~torch.isnan(self.X)).to(torch.float32)
            self.X = torch.tensor(torch.nan_to_num(self.X))
            # self.X = torch.tensor(tensorize_normalize(self.X))
            # self.X[self.missing_mask == 0] = 0
            self.time_steps = self.time_steps / torch.max(self.time_steps)
            self.tau = self.cal_tau()

    def _fetch_data_from_array(self, idx: int) -> Iterable:
        sample = [
            torch.tensor(idx),
            self.X[idx].to(torch.float32),
            self.missing_mask[idx].to(torch.float32),
            self.time_steps[idx].to(torch.float32),
            self.tau[idx].to(torch.float32),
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
        missing_mask = (~torch.isnan(X)).to(torch.float32)

        # 归一化数据，与原论文保持一致
        X = torch.nan_to_num(X)
        X = torch.tensor(tensorize_normalize(X.unsqueeze(0))).squeeze(0)
        X[missing_mask == 0] = 0

        # 归一化时间步
        time_steps = time_steps / torch.max(time_steps)

        # 计算时间差
        tau = self.cal_tau(time_steps=time_steps, missing_mask=missing_mask)

        sample = [
            torch.tensor(idx),
            X,
            missing_mask,
            time_steps,
            tau,
        ]

        # if the dataset has labels and is for training, then fetch it from the file
        if self.return_y:
            sample.append(torch.tensor(self.file_handle["y"][idx], dtype=torch.long))

        return sample

    def cal_tau(
            self,
            time_steps: Union[torch.Tensor, np.ndarray] = None,
            missing_mask: Union[torch.Tensor, np.ndarray] = None
    ) -> torch.Tensor:
        if time_steps is not None:
            time_steps = time_steps.cpu().numpy()
        else:
            time_steps = self.time_steps.cpu().numpy()
        if missing_mask is not None:
            missing_mask = missing_mask.cpu().numpy()
        else:
            missing_mask = self.missing_mask.cpu().numpy()
        if time_steps.ndim == 2:
            tmp_time = missing_mask * np.expand_dims(time_steps, axis=-1)  # [B,L,K]
        else:
            tmp_time = time_steps.copy()

        b, l, k = tmp_time.shape

        new_mask = missing_mask.copy()
        new_mask[:, 0, :] = 1
        tmp_time[new_mask == 0] = np.nan
        tmp_time = tmp_time.transpose((1, 0, 2))  # [L,B,K]
        tmp_time = np.reshape(tmp_time, (l, b * k))  # [L, B*K]

        # padding the missing value with the next value
        df1 = pd.DataFrame(tmp_time)
        df1 = df1.ffill()
        tmp_time = np.array(df1)

        tmp_time = np.reshape(tmp_time, (l, b, k))
        tmp_time = tmp_time.transpose((1, 0, 2))  # [B,L,K]

        tmp_time[:, 1:] -= tmp_time[:, :-1]
        del new_mask
        return torch.tensor(tmp_time * missing_mask).to(torch.float32)