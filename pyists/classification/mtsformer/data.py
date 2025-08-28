"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :data.py

from typing import Union, Iterable

import numpy as np
import torch

from pyists.data.dataset import TSBaseDataset


class DatasetForMSTFormer(TSBaseDataset):

    def __init__(
            self,
            data: Union[dict, str],
            return_time_step: bool = True,
            return_y: bool = True,
            return_static: bool = False,
            file_type: str = "hdf5",
    ):
        super(DatasetForMSTFormer, self).__init__(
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
            self.seq_len = torch.tensor([len(~torch.isnan(t)) for t in self.time_steps])
            self.missing_mask = (~torch.isnan(self.X)).to(torch.float32)

    def _fetch_data_from_array(self, idx: int) -> Iterable:
        sample = [
            torch.tensor(idx),
            self.X[idx].to(torch.float32),
            self.missing_mask[idx].to(torch.float32),
            self.time_steps[idx].to(torch.float32),
            self.seq_len[idx].to(torch.long),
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
        seq_len = torch.tensor([len(~torch.isnan(t)) for t in time_steps]).to(torch.long)
        missing_mask = (~torch.isnan(X)).to(torch.float32)
        X = torch.nan_to_num(X)

        sample = [
            torch.tensor(idx),
            X,
            missing_mask,
            time_steps,
            seq_len,
        ]

        if self.return_static:
            static = torch.from_numpy(self.file_handle["static"][idx]).to(torch.float32)
            sample.append(static)

        # if the dataset has labels and is for training, then fetch it from the file
        if self.return_y:
            sample.append(torch.tensor(self.file_handle["y"][idx], dtype=torch.long))

        return sample
