"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :model.py

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _Warpformer_Classifier
from .data import DatasetForWarpFormer
from ..base import BaseNNClassifier
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer


class Warpformer(BaseNNClassifier):
    def __init__(
            self,
            n_features: int = 23,
            n_classes: int = 2,
            d_model: int = 16,
            n_hidden: int = 32,
            n_layers: int = 3,
            n_head: int = 3,
            d_k: int = 8,
            d_v: int = 8,
            dropout: float = 0.0,
            class_weight= None,
            static_dim=0,
            batch_size: int = 128,
            epochs: int = 100,
            patience: int = 10,
            num_workers: int = 0,
            optimizer: Optimizer = Adam(lr=1e-3),
            saving_path: str = "./",
            model_saving_strategy: str = "best",
            verbose: bool = True,
            task: str = 'nan',
            warp_num: str = None,
            median_len: int = 50,
            full_attn: bool = True,
            hourly: bool = True,
            remove_rep: str = None,
            input_only: bool = True,
            dec_only: bool = True,
            warpfunc: str = 'l2',
            warpact: str = 'relu',
            nonneg_trans: str = 'sigmoid',
            only_down: bool = True,
            device: str = 'cuda'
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

        self.static_dim = static_dim
        self.class_weight = class_weight

        # set up the model
        self.model = _Warpformer_Classifier(
            n_features=n_features,
            n_classes=n_classes,
            d_model=d_model,
            n_hidden=n_hidden,
            n_layers=n_layers,
            n_head=n_head,
            d_k=d_k,
            d_v=d_v,
            dropout=dropout,
            task=task,
            warp_num=warp_num,
            full_attn=full_attn,
            hourly=hourly,
            median_len=median_len,
            remove_rep=remove_rep,
            input_only=input_only,
            dec_only=dec_only,
            warpfunc=warpfunc,
            warpact=warpact,
            nonneg_trans=nonneg_trans,
            only_down=only_down,
            device=device,
            class_weight=class_weight,
            static_dim=static_dim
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
                missing_mask,
                time_steps,
                tau,
                static,
                label
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "time_steps": time_steps,
                "tau": tau,
                "static": static,
                "label": label,
            }
        else:
            (
                indices,
                X,
                missing_mask,
                time_steps,
                tau,
                label
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "time_steps": time_steps,
                "tau": tau,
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
                time_steps,
                tau,
                static
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "time_steps": time_steps,
                "tau": tau,
                "static": static,
            }
        else:
            (
                indices,
                X,
                missing_mask,
                time_steps,
                tau
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "time_steps": time_steps,
                "tau": tau,
            }

        return inputs
        

    def fit(
            self,
            train_set: Union[dict, str],
            val_set: Optional[Union[dict, str]] = None,
            file_type: str = "hdf5",
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
        training_set = DatasetForWarpFormer(train_set, return_y=True, file_type=file_type, return_static=self.static_dim > 0)
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_loader = None
        if val_set is not None:
            val_set = DatasetForWarpFormer(val_set, return_y=True, file_type=file_type, return_static=self.static_dim > 0)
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
        self.model.eval()  # set the model as eval status to freeze it.
        test_set = DatasetForWarpFormer(
            test_set,
            return_y=False,
            file_type=file_type,
            return_static=self.static_dim > 0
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
