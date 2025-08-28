"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :model.py

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _LatentODE
from .data import DatasetForLatentODE, variable_time_collate_fn
from ..base import BaseNNClassifier
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer


class LatentODE(BaseNNClassifier):
    """The PyTorch implementation of the T-LSTM model."""

    def __init__(
        self,
        n_features: int,
        n_hidden: int,
        n_classes: int,
        n_steps: int,
        dropout_rate: int = 0,
        solver: str = "dopri5",
        odeint_rtol: float = 1e-2,
        odeint_atol: float = 1e-3,
        mse_weight: float = 0.01,
        kl_weight: float = 0.001,
        class_weight=None,
        rec_dims: int = 20,
        gen_layers: int = 1,
        rec_layers: int = 1,
        units: int = 100,
        gru_units: int = 100,
        static_dim: int = 0,
        batch_size: int = 32,
        epochs: int = 100,
        patience: Optional[int] = None,
        optimizer: Optional[Optimizer] = Adam(),
        num_workers: int = 0,
        device: Optional[Union[str, torch.device, list]] = None,
        saving_path: str = None,
        model_saving_strategy: Optional[str] = "best",
        verbose: bool = True,
        uniform_sampling: bool = False,
    ):
        super().__init__(
            n_classes,
            batch_size,
            epochs,
            patience,
            num_workers,
            device,
            saving_path,
            model_saving_strategy,
            verbose,
        )

        # set up the model
        self.static_dim = static_dim
        self.uniform_sampling = uniform_sampling
        self.model = _LatentODE(
            n_features=n_features,
            n_hidden=n_hidden,
            n_classes=n_classes,
            n_steps=n_steps,
            dropout=dropout_rate,
            solver=solver,
            class_weight=class_weight,
            rec_dims=rec_dims,
            gen_layers=gen_layers,
            rec_layers=rec_layers,
            units=units,
            gru_units=gru_units,
            static_dim=static_dim,
            odeint_rtol=odeint_rtol,
            odeint_atol=odeint_atol,
            mse_weight=mse_weight,
            kl_weight=kl_weight,
            device=device,
        )
        self._send_model_to_given_device()
        self._print_model_size()

        # set up the optimizer
        self.optimizer = optimizer

        # set up the optimizer
        self.optimizer.init_optimizer(self.model.parameters())

    def _assemble_input_for_training(self, data: dict) -> dict:
        """
        组装训练数据，数据已经通过 variable_time_collate_fn 处理

        Args:
            data: 包含批处理后数据的字典，格式为：
                - observed_data: (T, N, D) 观测数据
                - observed_tp: (T,) 观测时间点
                - observed_mask: (T, N, D) 观测掩码
                - labels: (N,) 标签
                - static: (N, static_dim) 静态特征（可选）

        Returns:
            device_data: 转移到指定设备的数据字典
        """
        # 数据已经通过 variable_time_collate_fn 处理，只需要确保在正确的设备上
        device_data = {}
        for key, value in data.items():
            if torch.is_tensor(value):
                device_data[key] = value.to(self.device)
            else:
                device_data[key] = value
        return device_data

    def _assemble_input_for_validating(self, data: dict) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: dict) -> dict:
        """
        组装测试数据，数据已经通过 variable_time_collate_fn 处理
        """
        return self._assemble_input_for_training(data)

    def fit(
        self,
        train_set: Union[dict, str],
        val_set: Optional[Union[dict, str]] = None,
        file_type: str = "hdf5",
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
        return_static = True if self.static_dim > 0 else False
        training_set = DatasetForLatentODE(
            train_set,
            return_y=True,
            file_type=file_type,
            return_static=return_static,
            uniform_sampling=self.uniform_sampling,
        )
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=lambda batch: variable_time_collate_fn(
                batch,
                device=self.device,
                data_type="train",
                uniform_sampling=self.uniform_sampling,
            ),
        )
        val_loader = None
        if val_set is not None:
            val_set = DatasetForLatentODE(
                val_set,
                return_y=True,
                file_type=file_type,
                return_static=return_static,
                uniform_sampling=self.uniform_sampling,
            )
            val_loader = DataLoader(
                val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                collate_fn=lambda batch: variable_time_collate_fn(
                    batch,
                    device=self.device,
                    data_type="val",
                    uniform_sampling=self.uniform_sampling,
                ),
            )

        # Step 2: calculate the number of model parameters and FLOPs
        self._get_model_flops_and_params(training_set)

        # Step 3: train the model and freeze it
        self._train_model(training_loader, val_loader)
        self.model.load_state_dict(self.best_model_dict)
        self.model.eval()  # set the model as eval status to freeze it.

        # Step 4: save the model if necessary
        self._auto_save_model_if_necessary(
            confirm_saving=self.model_saving_strategy == "best"
        )

    def predict(
        self,
        test_set: Union[dict, str],
        file_type: str = "hdf5",
    ) -> dict:
        self.model.eval()  # set the model as eval status to freeze it.
        return_static = True if self.static_dim > 0 else False
        test_set = DatasetForLatentODE(
            test_set,
            return_y=False,
            file_type=file_type,
            return_static=return_static,
            uniform_sampling=self.uniform_sampling,
        )
        test_loader = DataLoader(
            test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=lambda batch: variable_time_collate_fn(
                batch,
                device=self.device,
                data_type="test",
                uniform_sampling=self.uniform_sampling,
            ),
        )
        classification_collector = []
        with torch.no_grad():
            for idx, data in enumerate(test_loader):
                inputs = self._assemble_input_for_testing(data)
                results = self.model.forward(inputs, training=False)
                prediction = results["classification_pred"]
                classification_collector.append(prediction)

        classification = torch.cat(classification_collector).cpu().detach().numpy()

        result_dict = {
            "classification": classification,
        }
        return result_dict

    def classify(
        self, test_set: Union[dict, str], file_type: str = "hdf5"
    ) -> np.ndarray:
        result_dict = self.predict(test_set, file_type=file_type)
        return result_dict["classification"]
