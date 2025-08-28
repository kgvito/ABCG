"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :model.py

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _SeFT
from .data import DatasetForSeFT
from ..base import BaseNNClassifier
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer


class SeFT(BaseNNClassifier):
    """The PyTorch implementation of the SeFT model.

    """

    def __init__(
            self,
            n_classes,
            n_features,
            output_dims=64,
            n_phi_layers=3,
            phi_width=32,
            n_psi_layers=2,
            psi_width=64,
            dot_prod_dim=128,
            n_heads=4,
            max_timescale=100.0,
            n_positional_dims=4,
            static_dim=0,
            n_modalities=None,
            class_weight=None,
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
        super(SeFT, self).__init__(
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

        self.static_dim = static_dim
        self.class_weight = class_weight
        self.n_modalities = n_modalities

        # set up the model
        self.model = _SeFT(
            output_dims=output_dims,
            n_classes=n_classes,
            n_features=n_features,
            n_phi_layers=n_phi_layers,
            phi_width=phi_width,
            n_psi_layers=n_psi_layers,
            psi_width=psi_width,
            dot_prod_dim=dot_prod_dim,
            n_heads=n_heads,
            max_timescale=max_timescale,
            n_positional_dims=n_positional_dims,
            class_weight=class_weight,
            static_dim=static_dim,
            n_modalities=n_modalities,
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
                X,
                time_steps,
                lengths,
                measurements,
                static,
                label
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "lengths": lengths,
                "measurements": measurements,
                "static": static,
                "label": label,
            }
        else:
            (
                indices,
                X,
                time_steps,
                lengths,
                measurements,
                label
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "lengths": lengths,
                "measurements": measurements,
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
                time_steps,
                lengths,
                measurements,
                static
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "lengths": lengths,
                "measurements": measurements,
                "static": static
            }
        else:
            (
                indices,
                X,
                time_steps,
                lengths,
                measurements
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "lengths": lengths,
                "measurements": measurements,
            }

        return inputs

    def fit(
            self,
            train_set: Union[dict, str],
            val_set: Optional[Union[dict, str]] = None,
            file_type: str = "hdf5",
    ) -> None:
        return_static = True if self.static_dim > 0 else False
        # Step 1: wrap the input data with classes Dataset and DataLoader
        training_set = DatasetForSeFT(train_set, return_y=True, file_type=file_type, return_static=return_static)
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_loader = None
        if val_set is not None:
            val_set = DatasetForSeFT(val_set, return_y=True, file_type=file_type, return_static=return_static)
            val_loader = DataLoader(
                val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )

        # # Step 2: calculate the number of model parameters and FLOPs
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
        return_static = True if self.static_dim > 0 else False
        self.model.eval()  # set the model as eval status to freeze it.
        test_set = DatasetForSeFT(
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
