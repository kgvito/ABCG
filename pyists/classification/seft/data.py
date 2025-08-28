"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :data.py

from typing import Union, Iterable

import torch

from pyists.data.dataset import TSBaseDataset


class DatasetForSeFT(TSBaseDataset):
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
        super(DatasetForSeFT, self).__init__(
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
            self.time_steps[idx].to(torch.float32),
            self.seq_len[idx].to(torch.long),
            self.missing_mask[idx].to(torch.int64),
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
        missing_mask = (~torch.isnan(X)).to(torch.int64)

        time_steps = torch.from_numpy(self.file_handle["time_steps"][idx]).to(torch.float32)
        seq_len = torch.tensor([len(~torch.isnan(t)) for t in time_steps]).to(torch.long)
        X = torch.nan_to_num(X)

        sample = [
            torch.tensor(idx),
            X,
            time_steps,
            seq_len,
            missing_mask,
        ]
        if self.return_static:
            sample.append(torch.from_numpy(self.file_handle["static"][idx]).to(torch.float32))
        else:
            sample.append(self.static[idx].to(torch.float32))

            # if the dataset has labels and is for training, then fetch it from the file
            if self.return_y:
                sample.append(torch.tensor(self.file_handle["y"][idx], dtype=torch.long))

        return sample
