"""
The implementation of Raindrop for the partially-observed time-series classification task.

"""

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _TimeCheat
from .data import DatasetForTimeCheat
from pyists.classification.base import BaseNNClassifier
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer


class TimeCheat(BaseNNClassifier):
    def __init__(
        self,
        channels,
        n_classes,
        obs: int = 128,
        attn_head: int = 4,
        latent_dim: int = 128,
        n_layers: int = 2,
        ref_points: int = 128,
        n_patches: int = 8,
        dropout: float = 0.1,
        former_factor: int = 1,
        former_dff: int = 256,
        former_output_attention: bool = False,
        former_layers: int = 3,
        former_heads: int = 8,
        former_activation: str = "gelu",
        class_weight=None,
        static_dim: int = 0,
        batch_size=32,
        epochs=100,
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

        self.static_dim = static_dim

        # set up the model
        self.model = _TimeCheat(
            channels=channels,
            n_classes=n_classes,
            obs=obs,
            attn_head=attn_head,
            latent_dim=latent_dim,
            n_layers=n_layers,
            ref_points=ref_points,
            n_patches=n_patches,
            dropout=dropout,
            former_factor=former_factor,
            former_dff=former_dff,
            former_output_attention=former_output_attention,
            former_layers=former_layers,
            former_heads=former_heads,
            former_activation=former_activation,
            static_dim=static_dim,
            class_weight=class_weight,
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
                static,
                label,
            ) = self._send_data_to_given_device(data)
            bz, n_steps, n_features = X.shape
            inputs = {
                "X": X,
                "time_steps": time_steps,
                "missing_mask": missing_mask,
                "static": static,
                "label": label,
            }
        else:
            (
                indices,
                X,
                missing_mask,
                time_steps,
                label,
            ) = self._send_data_to_given_device(data)
            bz, n_steps, n_features = X.shape
            inputs = {
                "X": X,
                "time_steps": time_steps,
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
                time_steps,
                static,
            ) = self._send_data_to_given_device(data)
            bz, n_steps, n_features = X.shape
            lengths = torch.tensor([n_steps] * bz, dtype=torch.float)
            times = torch.tensor(range(n_steps), dtype=torch.float).repeat(bz, 1)
            inputs = {
                "X": X,
                "time_steps": time_steps,
                "missing_mask": missing_mask,
                "static": static,
            }
        else:
            (
                indices,
                X,
                missing_mask,
                time_steps,
            ) = self._send_data_to_given_device(data)
            bz, n_steps, n_features = X.shape
            lengths = torch.tensor([n_steps] * bz, dtype=torch.float)
            times = torch.tensor(range(n_steps), dtype=torch.float).repeat(bz, 1)
            inputs = {
                "X": X,
                "time_steps": time_steps,
                "missing_mask": missing_mask,
            }

        return inputs

    def fit(
        self,
        train_set: Union[dict, str],
        val_set: Optional[Union[dict, str]] = None,
        file_type: str = "hdf5",
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
        training_set = DatasetForTimeCheat(
            train_set,
            file_type=file_type,
            return_y=True,
            return_static=self.static_dim > 0,
        )
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_loader = None
        if val_set is not None:
            val_set = DatasetForTimeCheat(
                val_set,
                file_type=file_type,
                return_y=True,
                return_static=self.static_dim > 0,
            )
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
        self._auto_save_model_if_necessary(
            confirm_saving=self.model_saving_strategy == "best"
        )

    def predict(
        self,
        test_set: Union[dict, str],
        file_type: str = "hdf5",
    ) -> dict:
        self.model.eval()  # set the model as eval status to freeze it.
        test_set = DatasetForTimeCheat(
            test_set,
            return_y=False,
            file_type=file_type,
            return_static=self.static_dim > 0,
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
        file_type: str = "hdf5",
    ) -> np.ndarray:
        """Classify the input data with the trained model.

        Parameters
        ----------
        test_set :
            The data samples for testing, should be array-like of shape [n_samples, sequence length (n_steps),
            n_features], or a path string locating a data file, e.g. h5 file.

        file_type :
            The type of the given file if X is a path string.

        Returns
        -------
        array-like, shape [n_samples],
            Classification results of the given samples.
        """

        result_dict = self.predict(test_set, file_type=file_type)
        return result_dict["classification"]
