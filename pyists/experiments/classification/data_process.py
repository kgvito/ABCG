"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :data_process.py

from pyists.data.dataset.get_data.base import DataProcess


class ExperimentDataProcess(DataProcess):
    def __init__(
            self,
            dataset_name: str,
            missing_rate: float = 0.2,
            noise_rate: float = 0.1,
            download: bool = False,
            purging: bool = False,
            only_pickle: bool = False,
            subset: str = "all",
            **kwargs
    ):
        super().__init__(dataset_name, missing_rate, noise_rate, download=download, purging=purging, only_pickle=only_pickle, subset=subset, **kwargs)
        self.dataset_name = dataset_name

    def get_data(self):
        preprocessed_data = super().get_data()

        return preprocessed_data
