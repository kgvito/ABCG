"""
PyTorch M-RNN model for the time-series imputation task.

"""

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _MRNN
from .data import DatasetForMRNN
from pyists.classification.base import BaseNNClassifier
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer


class MRNN(BaseNNClassifier):

    def __init__(
            self,
            n_steps: int,
            n_features: int,
            rnn_hidden_size: int,
            n_classes: int = 1,
            n_layers: int = 1,
            static_dim: int = 0,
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

        self.n_steps = n_steps
        self.n_features = n_features
        self.rnn_hidden_size = rnn_hidden_size
        self.static_dim = static_dim
        self.class_weight = class_weight

        # set up the model
        self.model = _MRNN(
            n_steps=self.n_steps,
            n_features=self.n_features,
            rnn_hidden_size=self.rnn_hidden_size,
            n_classes=n_classes,
            n_layers=n_layers,
            static_dim=self.static_dim,
            class_weight=self.class_weight,
        )
        self._send_model_to_given_device()
        self._print_model_size()

        # set up the optimizer
        self.optimizer = optimizer
        self.optimizer.init_optimizer(self.model.parameters())

    def _assemble_input_for_training(self, data: list) -> dict:
        if self.static_dim > 0:
            # fetch data
            (
                indices,
                X,
                missing_mask,
                deltas,
                back_X,
                back_missing_mask,
                back_deltas,
                static,
                label,
            ) = self._send_data_to_given_device(data)

            # assemble input data
            inputs = {
                "indices": indices,
                "forward": {
                    "X": X,
                    "missing_mask": missing_mask,
                    "deltas": deltas,
                },
                "backward": {
                    "X": back_X,
                    "missing_mask": back_missing_mask,
                    "deltas": back_deltas,
                },
                "static": static,
                "label": label,
            }
        else:
            # fetch data
            (
                indices,
                X,
                missing_mask,
                deltas,
                back_X,
                back_missing_mask,
                back_deltas,
                label,
            ) = self._send_data_to_given_device(data)

            # assemble input data
            inputs = {
                "indices": indices,
                "forward": {
                    "X": X,
                    "missing_mask": missing_mask,
                    "deltas": deltas,
                },
                "backward": {
                    "X": back_X,
                    "missing_mask": back_missing_mask,
                    "deltas": back_deltas,
                },
                "label": label,
            }

        return inputs

    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        if self.static_dim > 0:
            # fetch data
            (
                indices,
                X,
                missing_mask,
                deltas,
                back_X,
                back_missing_mask,
                back_deltas,
                static,
            ) = self._send_data_to_given_device(data)

            # assemble input data
            inputs = {
                "indices": indices,
                "forward": {
                    "X": X,
                    "missing_mask": missing_mask,
                    "deltas": deltas,
                },
                "backward": {
                    "X": back_X,
                    "missing_mask": back_missing_mask,
                    "deltas": back_deltas,
                },
                "static": static,
            }
        else:
            # fetch data
            (
                indices,
                X,
                missing_mask,
                deltas,
                back_X,
                back_missing_mask,
                back_deltas,
            ) = self._send_data_to_given_device(data)

            # assemble input data
            inputs = {
                "indices": indices,
                "forward": {
                    "X": X,
                    "missing_mask": missing_mask,
                    "deltas": deltas,
                },
                "backward": {
                    "X": back_X,
                    "missing_mask": back_missing_mask,
                    "deltas": back_deltas,
                },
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
        training_set = DatasetForMRNN(train_set, return_X_ori=False, return_y=True, file_type=file_type,
                                      return_static=return_static)
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_loader = None
        if val_set is not None:
            val_set = DatasetForMRNN(val_set, return_X_ori=False, return_y=True, file_type=file_type,
                                     return_static=return_static)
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
        test_set = DatasetForMRNN(test_set, return_X_ori=False, return_y=False, file_type=file_type,
                                  return_static=return_static)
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
