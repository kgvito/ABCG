"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :model.py

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _DualDynamics
from .data import DatasetForDualDynamics
from ..base import BaseNNClassifier
from pyists.net.modules.dual_dynamics.vector_fields import SingleHiddenLayerT
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer


class DualDynamics(BaseNNClassifier):
    """The PyTorch implementation of the RNN model.

    """
    def __init__(
            self,
            input_channels,
            n_classes,
            hidden_channels,
            num_hidden_layers,
            output_channels,
            input_option='x',
            flow_option='n',
            static_dim=None,
            class_weight=None,
            uniform_sampling: bool = False,
            batch_size: int = 32,
            epochs: int = 100,
            patience: Optional[int] = None,
            optimizer: Optional[Optimizer] = Adam(),
            num_workers: int = 0,
            device: Optional[Union[str, torch.device, list]] = None,
            saving_path: str = None,
            model_saving_strategy: Optional[str] = "best",
            verbose: bool = True,
    ):
        super(DualDynamics, self).__init__(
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

        self.uniform_sampling = uniform_sampling
        self.static_dim = static_dim
        
        # 数据加载设置
        self.pin_memory = torch.cuda.is_available()  

        # set up the model
        self.model = _DualDynamics(
            input_channels=input_channels,
            hidden_channels=hidden_channels,
            num_hidden_layers=num_hidden_layers,
            output_channels=output_channels,
            n_classes=n_classes,
            input_option=input_option,
            flow_option=flow_option,
            class_weight=class_weight,
            static_dim=static_dim,
        )
        self._send_model_to_given_device()
        self._print_model_size()

        # set up the optimizer
        self.optimizer = optimizer
        self.optimizer.init_optimizer(self.model.parameters())

    def _assemble_input_for_training(self, data: list) -> dict:
        if self.static_dim > 0:
            (
                indices,
                times,
                X,
                coffes,
                final_indices,
                static,
                label
            ) = self._send_data_to_given_device(data)

            inputs = {
                'times': times,
                "X": X,
                "coffes": coffes,
                "final_indices": final_indices,
                "label": label,
                "static": static,
            }
        else:
            (
                indices,
                times,
                X,
                coffes,
                final_indices,
                label,
            ) = self._send_data_to_given_device(data)

            inputs = {
                'times': times,
                "X": X,
                "coffes": coffes,
                "final_indices": final_indices,
                "label": label,
            }

        return inputs

    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        if self.static_dim > 0:
            indices, times, X, coffes, final_indices, static = self._send_data_to_given_device(data)

            inputs = {
                'times': times,
                "X": X,
                "coffes": coffes,
                "final_indices": final_indices,
                "static": static,
            }
        else:
            indices, times, X, coffes, final_indices = self._send_data_to_given_device(data)

            inputs = {
                'times': times,
                "X": X,
                "coffes": coffes,
                "final_indices": final_indices,
            }

        return inputs

    def fit(
            self,
            train_set: Union[dict, str],
            val_set: Optional[Union[dict, str]] = None,
            file_type: str = "hdf5",
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
        training_set = DatasetForDualDynamics(train_set, return_y=True, file_type=file_type, uniform_sampling=self.uniform_sampling, return_static=self.static_dim > 0)
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
        val_loader = None
        if val_set is not None:
            val_set = DatasetForDualDynamics(val_set, return_y=True, file_type=file_type, uniform_sampling=self.uniform_sampling, return_static=self.static_dim > 0)
            val_loader = DataLoader(
                val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
            )

        # Step 2: calculate the number of model parameters and FLOPs
        self._get_model_flops_and_params(training_set)

        # Step 3: train the model and freeze it
        self._train_model(training_loader, val_loader)
        self.model.load_state_dict(self.best_model_dict)
        self.model.eval()  # set the model as eval status to freeze it.

        # Step 4: save the model if necessary
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

    def predict(
            self,
            test_set: Union[dict, str],
            file_type: str = "hdf5",
    ) -> dict:
        self.model.eval()  # set the model as eval status to freeze it.
        test_set = DatasetForDualDynamics(
            test_set,
            return_y=False,
            file_type=file_type,
            uniform_sampling=self.uniform_sampling,
            return_static=self.static_dim > 0,
        )
        test_loader = DataLoader(
            test_set,
            batch_size=self.batch_size * 2,  # 推理时可以使用更大的批量
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
        classification_collector = []
        
        with torch.no_grad():
            for idx, data in enumerate(test_loader):
                inputs = self._assemble_input_for_testing(data)
                results = self.model.forward(inputs, training=False)
                prediction = results["classification_pred"]
                classification_collector.append(prediction.cpu())

        classification = torch.cat(classification_collector).detach().numpy()

        result_dict = {
            "classification": classification,
        }
        return result_dict

    def classify(
            self,
            test_set: Union[dict, str],
            file_type: str = "hdf5"
    ) -> np.ndarray:
        result_dict = self.predict(test_set, file_type=file_type)
        return result_dict["classification"]
