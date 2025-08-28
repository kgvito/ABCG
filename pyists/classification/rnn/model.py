"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :model.py

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _RNN
from .data import DatasetForRNN
from ..base import BaseNNClassifier
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer


class RNN(BaseNNClassifier):
    """The PyTorch implementation of the RNN model.

    """

    def __init__(
            self,
            n_features: int,
            d_hidden: int,
            n_classes: int,
            n_layers: int = 1,
            bias: bool = True,
            batch_first: bool = False,
            dropout: float = 0.,
            bidirectional: bool = False,
            rnn_mode: str = 'LSTM',
            class_weight=None,
            batch_size: int = 32,
            static_dim: Optional[int] = 0,
            epochs: int = 100,
            patience: Optional[int] = None,
            optimizer: Optional[Optimizer] = Adam(),
            num_workers: int = 0,
            device: Optional[Union[str, torch.device, list]] = None,
            saving_path: str = None,
            model_saving_strategy: Optional[str] = "best",
            verbose: bool = True,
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

        self.n_features = n_features
        self.d_hidden = d_hidden
        # model hype-parameters
        self.n_layers = n_layers
        self.bias = bias
        self.batch_first = batch_first
        self.bidirectional = bidirectional
        self.rnn_mode = rnn_mode
        self.dropout = dropout
        self.static_dim = static_dim
        self.class_weight = class_weight

        # set up the model
        self.model = _RNN(
            n_features,
            d_hidden,
            n_classes,
            n_layers,
            bias,
            batch_first,
            dropout,
            bidirectional,
            rnn_mode,
            static_dim,
            class_weight,
        )
        self.static_dim = static_dim
        self._send_model_to_given_device()
        self._print_model_size()

        # set up the optimizer
        self.optimizer = optimizer
        self.optimizer.init_optimizer(self.model.parameters())

    def _assemble_input_for_training(self, data: list) -> dict:
        if self.static_dim > 0:
            (
                indices,
                X,
                missing_mask,
                static,
                label
            ) = self._send_data_to_given_device(data)
            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "static": static,
                "label": label,
            }
        else:
            (
                indices,
                X,
                missing_mask,
                label
            ) = self._send_data_to_given_device(data)
            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "label": label,
            }

        return inputs

    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        if self.static_dim > 0:
            (
                indices,
                X,
                missing_mask,
                static,
            ) = self._send_data_to_given_device(data)
            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "static": static,
            }
        else:
            (
                indices,
                X,
                missing_mask,
            ) = self._send_data_to_given_device(data)
            inputs = {
                "X": X,
                "missing_mask": missing_mask,
            }

        return inputs

    def fit(
            self,
            train_set: Union[dict, str],
            val_set: Optional[Union[dict, str]] = None,
            file_type: str = "hdf5",
    ) -> None:
        if self.static_dim > 0:
            return_static = True
        else:
            return_static = False
        # Step 1: wrap the input data with classes Dataset and DataLoader
        training_set = DatasetForRNN(train_set, return_y=True, file_type=file_type, return_static=return_static)
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_loader = None
        if val_set is not None:
            val_set = DatasetForRNN(val_set, return_y=True, file_type=file_type, return_static=return_static)
            val_loader = DataLoader(
                val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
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
        if self.static_dim > 0:
            return_static = True
        else:
            return_static = False
        self.model.eval()  # set the model as eval status to freeze it.
        test_set = DatasetForRNN(
            test_set,
            return_y=False,
            file_type=file_type,
            return_static=return_static
        )
        test_loader = DataLoader(
            test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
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
            self,
            test_set: Union[dict, str],
            file_type: str = "hdf5"
    ) -> np.ndarray:
        result_dict = self.predict(test_set, file_type=file_type)
        return result_dict["classification"]
