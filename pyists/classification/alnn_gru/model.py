"""
The implementation of ALNN-GRU for the partially-observed time-series classification task.
"""

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _ALNN_GRU
from .data import DatasetForALNN_GRU
from pyists.classification.base import BaseNNClassifier
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer


class ALNN_GRU(BaseNNClassifier):
    """The PyTorch implementation of the ALNN-GRU model.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_classes :
        The number of classes in the classification task.

    max_time :
        Maximum time span for the time series.

    init_time :
        Initial time point.

    time_interval :
        Time interval for reference points.

    type_distance :
        Type of distance function. Can be "abs" or "square".

    gru_unit :
        The size of the GRU hidden state.
        
    gru_dropout :
        Dropout rate for the GRU layer.
        
    pseudo_latent_dropout :
        Dropout rate for the pseudo-latent layer.
        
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
            max_time: float = 24,
            init_time: float = 0,
            time_interval: int = 1,
            type_distance: str = "abs",
            gru_unit: int = 168,
            gru_dropout: float = 0.0,
            pseudo_latent_dropout: float = 0.0,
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
        self.max_time = max_time
        self.init_time = init_time
        self.time_interval = time_interval
        self.type_distance = type_distance
        self.gru_unit = gru_unit
        self.gru_dropout = gru_dropout
        self.pseudo_latent_dropout = pseudo_latent_dropout
        self.static_dim = static_dim
        self.class_weight = class_weight

        # set up the model
        self.model = _ALNN_GRU(
            n_features=self.n_features,
            n_classes=self.n_classes,
            max_time=self.max_time,
            init_time=self.init_time,
            time_interval=self.time_interval,
            type_distance=self.type_distance,
            gru_unit=self.gru_unit,
            gru_dropout=self.gru_dropout,
            pseudo_latent_dropout=self.pseudo_latent_dropout,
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
            [2]: timestamps
            [3]: missing_mask
            [4]: deltas
            [5]: static (optional)
            [6]: label
            
        Returns
        -------
        dict
            Input dictionary for the model
        """
        # Basic inputs
        inputs = {
            "X": data[1],
            "timestamps": data[2],
            "missing_mask": data[3],
            "deltas": data[4],
        }
        
        # Add static features if available
        if self.static_dim > 0:
            inputs["static"] = data[5]
            inputs["label"] = data[6]
        else:
            inputs["label"] = data[5]
            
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
            [2]: timestamps
            [3]: missing_mask
            [4]: deltas
            [5]: static (optional)
            
        Returns
        -------
        dict
            Input dictionary for the model
        """
        # Basic inputs
        inputs = {
            "X": data[1],
            "timestamps": data[2],
            "missing_mask": data[3],
            "deltas": data[4],
        }
        
        # Add static features if available
        if self.static_dim > 0 and len(data) > 5:
            inputs["static"] = data[5]
            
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
        training_set = DatasetForALNN_GRU(train_set, file_type=file_type, return_y=True, return_static=return_static)
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        
        val_loader = None
        if val_set is not None:
            val_set = DatasetForALNN_GRU(val_set, file_type=file_type, return_y=True, return_static=return_static)
            val_loader = DataLoader(
                val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )

        # Step 2: calculate the number of model parameters and FLOPs
        self._get_model_flops_and_params_custom(training_set)

        # Step 3: train the model and freeze it
        self._train_model(training_loader, val_loader)
        self.model.load_state_dict(self.best_model_dict)
        self.model.eval()  # set the model as eval status to freeze it.

        # Step 4: save the model if necessary
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")
    
    def _get_model_flops_and_params_custom(self, dataset):
        """
        Custom method to calculate model parameters for ALNN-GRU.
        Avoids thop library issues with dynamically initialized GRU.
        """
        from torch.utils.data import DataLoader
        
        # Create a data loader to get a sample for initialization
        training_loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
        )
        self.model.eval()
        
        # Get the first batch to initialize dynamic GRU
        inputs = next(iter(training_loader))
        inputs = self._assemble_input_for_training(inputs)
        
        # Perform a forward pass to initialize the dynamic GRU layer
        with torch.no_grad():
            _ = self.model(inputs, training=False)
        
        # Now calculate total parameters after GRU is initialized
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.params = round(total_params / 1e6, 2)
        
        # Set FLOPs to 0 since thop doesn't work with dynamic GRU
        self.flops = 0.0
        
        print(f"Model Parameters: {self.params}M Parameters (FLOPs calculation skipped for dynamic GRU).")

    def predict(
            self,
            test_set: Union[dict, str],
            file_type: str = "hdf5",
    ) -> np.ndarray:
        """Predict the probabilities of samples in test_set.

        Parameters
        ----------
        test_set :
            The test set for model evaluation, should be a dictionary including keys as 'X', or a path string locating
            a data file.
            If it is a dict, X should be array-like of shape [n_samples, sequence length (n_steps), n_features],
            which is time-series data for input, can contain missing values.
            If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
            key-value pairs like a dict, and it has to include keys as 'X'.

        file_type :
            The type of the given file if test_set is a path string.

        Returns
        -------
        np.ndarray,
            Predicted probabilities of the positive class, with shape [n_samples].
        """
        return_static = True if self.static_dim > 0 else False
        
        test_set = DatasetForALNN_GRU(test_set, file_type=file_type, return_y=False, return_static=return_static)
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
        """Classify the samples in test_set.

        Parameters
        ----------
        test_set :
            The test set for model evaluation, should be a dictionary including keys as 'X', or a path string locating
            a data file.
            If it is a dict, X should be array-like of shape [n_samples, sequence length (n_steps), n_features],
            which is time-series data for input, can contain missing values.
            If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
            key-value pairs like a dict, and it has to include keys as 'X'.

        file_type :
            The type of the given file if test_set is a path string.

        Returns
        -------
        np.ndarray,
            Predicted class labels, with shape [n_samples].
        """
        result_dict = self.predict(test_set, file_type=file_type)
        return result_dict["classification"]