"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :model.py

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _IVPVAE
from .data import DatasetForIVPVAE
from pyists.classification.base import BaseNNClassifier
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer


class IVPVAE(BaseNNClassifier):
    """The PyTorch implementation of the RNN model.

    """

    def __init__(
            self,
            variable_num,
            latent_dim,
            hidden_dim=128,
            hidden_layers=3,
            odenet="concat",
            activation="ELU",
            final_activation="Tanh",
            ode_solver="dopri5",
            solver_step=0.05,
            atol=1e-4,
            rtol=1e-3,
            flow_layers=2,
            time_net="TimeTanh",
            time_hidden_dim=8,
            n_classes: int = 2,
            obsrv_std=0.01,
            prior_mu=0.0,
            prior_std=1.0,
            extrap_full=True,
            combine_methods="average",
            norm=False,
            kl_coef=1.0,
            ratio_zz=0.,
            ivp_solver="resnetflow",
            classifier_input='z0',
            static_dim=0,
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
        super(IVPVAE, self).__init__(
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
        self.uniform_sampling = uniform_sampling

        # set up the model
        self.model = _IVPVAE(
            variable_num=variable_num,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            ivp_solver=ivp_solver,
            odenet=odenet,
            activation=activation,
            final_activation=final_activation,
            ode_solver=ode_solver,
            solver_step=solver_step,
            atol=atol,
            rtol=rtol,
            flow_layers=flow_layers,
            time_net=time_net,
            time_hidden_dim=time_hidden_dim,
            latent_dim=latent_dim,
            obsrv_std=obsrv_std,
            prior_mu=prior_mu,
            prior_std=prior_std,
            extrap_full=extrap_full,
            combine_methods=combine_methods,
            norm=norm,
            kl_coef=kl_coef,
            ratio_zz=ratio_zz,
            classifier_input=classifier_input,
            num_classes=n_classes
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
                missing_mask,
                static,
                label
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "missing_mask": missing_mask,
                "static": static,
                "label": label,
                "times_out": time_steps,
                "data_out": X,
                "mask_out": missing_mask,
            }
        else:
            (
                indices,
                X,
                time_steps,
                missing_mask,
                label
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "missing_mask": missing_mask,
                "label": label,
                "times_out": time_steps,
                "data_out": X,
                "mask_out": missing_mask,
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
                missing_mask,
                static
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "missing_mask": missing_mask,
                "static": static,
                "times_out": time_steps,
                "data_out": X,
                "mask_out": missing_mask,
            }
        else:
            (
                indices,
                X,
                time_steps,
                missing_mask) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "missing_mask": missing_mask,
                "times_out": time_steps,
                "data_out": X,
                "mask_out": missing_mask,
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
        training_set = DatasetForIVPVAE(train_set, return_y=True, file_type=file_type, return_static=return_static, uniform_sampling=self.uniform_sampling)
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_loader = None
        if val_set is not None:
            val_set = DatasetForIVPVAE(val_set, return_y=True, file_type=file_type, return_static=return_static, uniform_sampling=self.uniform_sampling)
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
        return_static = True if self.static_dim > 0 else False
        self.model.eval()  # set the model as eval status to freeze it.
        test_set = DatasetForIVPVAE(
            test_set,
            return_y=False,
            file_type=file_type,
            return_static=return_static,
            uniform_sampling=self.uniform_sampling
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
