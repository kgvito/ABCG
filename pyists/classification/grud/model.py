"""
The implementation of GRU-D for the partially-observed time-series classification task.
"""

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _GRUD
from .data import DatasetForGRUD
from pyists.classification.base import BaseNNClassifier
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer


class GRUD(BaseNNClassifier):
    """The PyTorch implementation of the GRU-D model :cite:`che2018GRUD`.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_classes :
        The number of classes in the classification task.

    hidden_size :
        The size of the RNN hidden state.
        
    dropout :
        Dropout rate for regularization.
        
    static_dim :
        Dimension of static features. Set to 0 if no static features are used.
        
    class_weight :
        Weights for each class for the loss function. Useful for imbalanced datasets.

    batch_size :
        The batch size for training and evaluating the model.

    epochs :
        The number of epochs for training the model.

    patience :
        The patience for the early-stopping mechanism. Given a positive integer, the training process will be
        stopped when the model does not perform better after that number of epochs.
        Leaving it default as None will disable the early-stopping.
    """

    def __init__(
            self,
            n_steps: int,
            n_features: int,
            n_classes: int,
            hidden_size: int,
            dropout: float = 0.0,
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
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.static_dim = static_dim
        self.class_weight = class_weight

        # set up the model
        self.model = _GRUD(
            n_features=self.n_features,
            hidden_size=self.hidden_size,
            n_classes=self.n_classes,
            dropout=self.dropout,
            static_dim=self.static_dim,
            class_weight=self.class_weight
        )
        self._send_model_to_given_device()
        self._print_model_size()

        # set up the optimizer
        self.optimizer = optimizer
        self.optimizer.init_optimizer(self.model.parameters())

    def _assemble_input_for_training(self, data: list) -> dict:
        """Assemble input data for training.
        
        Parameters
        ----------
        data : list
            Data from DataLoader, containing:
            [0]: index
            [1]: X
            [2]: X_filledLOCF
            [3]: missing_mask
            [4]: deltas
            [5]: empirical_mean
            [6]: seq_len
            [7]: static (optional)
            [8]: label
            
        Returns
        -------
        dict
            Input dictionary for the model
        """
        # Basic inputs
        inputs = {
            "X": data[1],
            "X_filledLOCF": data[2],
            "missing_mask": data[3],
            "deltas": data[4],
            "empirical_mean": data[5],
            "seq_len": data[6],
        }
        
        # Add static features if available
        if self.static_dim > 0:
            inputs["static"] = data[7]
            inputs["label"] = data[8]
        else:
            inputs["label"] = data[7]
            
        # Send all inputs to device
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        
        return inputs
    
    def _assemble_input_for_validating(self, data):
        return self._assemble_input_for_training(data)
    

    def _assemble_input_for_testing(self, data: list) -> dict:
        """Assemble input data for testing.
        
        Parameters
        ----------
        data : list
            Data from DataLoader, containing:
            [0]: index
            [1]: X
            [2]: X_filledLOCF
            [3]: missing_mask
            [4]: deltas
            [5]: empirical_mean
            [6]: seq_len
            [7]: static (optional)
            
        Returns
        -------
        dict
            Input dictionary for the model
        """
        # Basic inputs
        inputs = {
            "X": data[1],
            "X_filledLOCF": data[2],
            "missing_mask": data[3],
            "deltas": data[4],
            "empirical_mean": data[5],
            "seq_len": data[6],
        }
        
        # Add static features if available
        if self.static_dim > 0 and len(data) > 7:
            inputs["static"] = data[7]
            
        # Send all inputs to device
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        
        return inputs

    def fit(
            self,
            train_set: Union[dict, str],
            val_set: Optional[Union[dict, str]] = None,
            file_type: str = "hdf5",
    ) -> None:
        """Train the model.
        
        Parameters
        ----------
        train_set : Union[dict, str]
            Training dataset
        val_set : Optional[Union[dict, str]]
            Validation dataset
        file_type : str
            File type if datasets are provided as paths
        """
        return_static = True if self.static_dim > 0 else False
        
        # Step 1: wrap the input data with classes Dataset and DataLoader
        training_set = DatasetForGRUD(train_set, file_type=file_type, return_y=True, return_static=return_static)
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        
        val_loader = None
        if val_set is not None:
            val_set = DatasetForGRUD(val_set, file_type=file_type, return_y=True, return_static=return_static)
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
        """Predict using the trained model.
        
        Parameters
        ----------
        test_set : Union[dict, str]
            Test dataset
        file_type : str
            File type if dataset is provided as path
            
        Returns
        -------
        dict
            Dictionary containing classification predictions
        """
        return_static = True if self.static_dim > 0 else False
        self.model.eval()  # set the model as eval status to freeze it.
        
        test_set = DatasetForGRUD(test_set, return_y=False, file_type=file_type, return_static=return_static)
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
