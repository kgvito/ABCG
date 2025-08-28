"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :data.py

from typing import Union, Iterable

import torch

from pyists.data.dataset import TSBaseDataset
from pyists.data.utils import _parse_delta_torch


class DatasetForABCG(TSBaseDataset):
    def __init__(
        self,
        data: Union[dict, str],
        return_time_step: bool = True,
        return_y: bool = True,
        return_static: bool = False,
        return_smooth_X: bool = True,
        file_type: str = "hdf5",
        smooth_type: str = "raw",
    ):
        super(DatasetForABCG, self).__init__(
            data=data,
            return_X_ori=False,
            return_X_pred=False,
            return_time_steps=return_time_step,
            return_y=return_y,
            return_static=return_static,
            return_smooth_X=return_smooth_X,
            file_type=file_type,
        )
        if not isinstance(self.data, str):  # data from array
            self.missing_mask = (~torch.isnan(self.X)).to(torch.float32)
            self.X = torch.nan_to_num(self.X)

            if torch.isnan(self.time_steps).any():
                self.time_steps = torch.nan_to_num(self.time_steps, nan=-1.0)
            

            self.time_mask = (~torch.isnan(self.time_steps)).to(torch.float32)

            if self.time_steps.isnan().any():
                self.time_steps = (
                    torch.linspace(0, 1, self.X.shape[1])
                    .unsqueeze(0)
                    .repeat(self.X.shape[0], 1)
                )

            if self.time_steps.dim() == 2:
                self.time_steps = self.time_steps.unsqueeze(2)

            if self.smooth_X.dim() == 2:
                self.smooth_X = self.smooth_X.unsqueeze(2)
            
            if smooth_type == "raw":
                self.smooth_X = self.X
            elif smooth_type == "smooth":
                self.X = self.smooth_X
                self.missing_mask = torch.ones_like(self.X)
                self.time_steps = torch.linspace(0, 1, self.X.shape[1])
                self.time_steps = self.time_steps.repeat(self.X.shape[0], 1).unsqueeze(2)
            else:
                pass
                

            if self.return_static:
                self.static = self.static.to(torch.float32)

            self.delta_t = _parse_delta_torch(self.missing_mask)

    def _fetch_data_from_array(self, idx: int) -> Iterable:
        sample = [
            torch.tensor(idx),
            self.X[idx].to(torch.float32),
            self.time_steps[idx].to(torch.float32),
            self.missing_mask[idx].to(torch.float32),
            self.time_mask[idx].to(torch.float32),
            self.delta_t[idx].to(torch.float32),
        ]
        if self.return_smooth_X:
            sample.append(self.smooth_X[idx].to(torch.float32))

        if self.return_static:
            sample.append(self.static[idx].to(torch.float32))

        if self.return_y:
            sample.append(self.y[idx].to(torch.long))

        return sample

    def _fetch_data_from_file(self, idx: int) -> Iterable:

        if self.file_handle is None:
            self.file_handle = self._open_file_handle()

        X = torch.from_numpy(self.file_handle["X"][idx]).to(torch.float32)
        time_steps = torch.from_numpy(self.file_handle["time_steps"][idx]).to(
            torch.float32
        )
        X = torch.nan_to_num(X)
        missing_mask = (~torch.isnan(X)).to(torch.float32)
        delta_t = _parse_delta_torch(missing_mask)

        sample = [
            torch.tensor(idx),
            X,
            time_steps,
            missing_mask,
            delta_t,
        ]

        if self.return_smooth_X:
            sample.append(
                torch.from_numpy(self.file_handle["smooth_X"][idx]).to(torch.float32)
            )

        if self.return_static:
            assert (
                self.file_handle["static"] is not None
            ), "Static data is not provided!"
            sample.append(
                torch.from_numpy(self.file_handle["static"][idx]).to(torch.float32)
            )

        # if the dataset has labels and is for training, then fetch it from the file
        if self.return_y:
            sample.append(torch.tensor(self.file_handle["y"][idx], dtype=torch.long))

        return sample
