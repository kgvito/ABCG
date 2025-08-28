"""Model class for DiffODE classification.

This module contains the model class for DiffODE, which handles the training process
and inherits from BaseNNClassifier.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from typing import Union, Optional

from pyists.classification.base import BaseNNClassifier
from pyists.optim import Adam
from pyists.utils.logging import logger
from pyists.utils.metrics import calc_binary_classification_metrics

from .core import _DiffODE
from .data import DatasetForDiffODE


def collate_fn(batch):
    """Custom collate function for DiffODE DataLoader.
    
    Parameters
    ----------
    batch : list
        A list of dictionaries from DatasetForDiffODE.
        
    Returns
    -------
    batch : list
        The same batch list, preserving dictionary structure.
    """
    return batch


class DiffODE(BaseNNClassifier):
    """The PyTorch implementation of the DiffODE model for classification.
    
    DiffODE combines diffusion models with graph neural networks for time series classification.
    It uses a denoising diffusion process to learn robust representations of time series data.
    
    Parameters
    ----------
    n_classes :
        The number of classes in the classification task.
        
    seq_len :
        The length of the input time series.
        
    num_nodes :
        Number of nodes in the graph structure. If None, will be inferred from data.
        
    hidden_dim :
        Hidden dimension of the model.
        
    num_layers :
        Number of layers in the UGnet.
        
    dropout :
        Dropout rate.
        
    time_embed_dim :
        Dimension of time embedding.
        
    node_embed_dim :
        Dimension of node embedding.
        
    pos_embed_dim :
        Dimension of positional embedding.
        
    num_train_timesteps :
        Number of training timesteps for diffusion.
        
    beta_start :
        Starting beta value for diffusion schedule.
        
    beta_end :
        Ending beta value for diffusion schedule.
        
    beta_schedule :
        Type of beta schedule ('linear' or 'cosine').
        
    batch_size :
        Batch size for training.
        
    epochs :
        Number of training epochs.
        
    patience :
        Patience for early stopping.
        
    optimizer :
        Optimizer configuration.
        
    num_workers :
        Number of workers for data loading.
        
    device :
        Device to run the model on.
        
    saving_path :
        Path to save the model.
        
    model_saving_strategy :
        Strategy for saving the model ('best' or 'better').
        
    """
    
    def __init__(
        self,
        n_classes: int,
        seq_len: int,
        num_nodes: Optional[int] = None,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.1,
        time_embed_dim: int = 128,
        node_embed_dim: int = 32,
        pos_embed_dim: int = 32,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        static_dim: int = 0,
        class_weight=None,
        batch_size: int = 32,
        epochs: int = 100,
        patience: int = 10,
        optimizer: dict = None,
        num_workers: int = 0,
        device: Union[str, torch.device, list] = None,
        saving_path: str = None,
        model_saving_strategy: str = "best",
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
        )
        
        self.seq_len = seq_len
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.time_embed_dim = time_embed_dim
        self.node_embed_dim = node_embed_dim
        self.pos_embed_dim = pos_embed_dim
        self.num_train_timesteps = num_train_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_schedule = beta_schedule
        self.static_dim = static_dim
        self.class_weight = class_weight
        
        
        
        # Set default optimizer
        if optimizer is None:
            self.optimizer = Adam(lr=1e-3, weight_decay=1e-5)
        else:
            self.optimizer = optimizer
            
        # Model will be initialized in fit method
        self.model = None
        
    def _assemble_input_for_training(self, data: list) -> dict:
        """Assemble input data for training.
        
        Parameters
        ----------
        data :
            A list of data samples from DataLoader.
            
        Returns
        -------
        inputs :
            A dictionary containing assembled input data.
        """
        # Extract data from batch
        indices = torch.stack([sample["index"] for sample in data])
        X = torch.stack([sample["X"] for sample in data])
        missing_mask = torch.stack([sample["missing_mask"] for sample in data])
        deltas = torch.stack([sample["deltas"] for sample in data])
        timestamps = torch.stack([sample["timestamps"] for sample in data])
        labels = torch.stack([sample["y"] for sample in data])
        
        # Move to device
        inputs = {
            "X": X.to(self.device),
            "missing_mask": missing_mask.to(self.device),
            "deltas": deltas.to(self.device),
            "timestamps": timestamps.to(self.device),
            "label": labels.to(self.device),
        }
        
        # Add static features if available
        if "static" in data[0]:
            static = torch.stack([sample["static"] for sample in data])
            inputs["static"] = static.to(self.device)
            
        return inputs
        
    def _assemble_input_for_validating(self, data: list) -> dict:
        """Assemble input data for validation.
        
        Parameters
        ----------
        data :
            A list of data samples from DataLoader.
            
        Returns
        -------
        inputs :
            A dictionary containing assembled input data.
        """
        return self._assemble_input_for_training(data)
        
    def _assemble_input_for_testing(self, data: list) -> dict:
        """Assemble input data for testing.
        
        Parameters
        ----------
        data :
            A list of data samples from DataLoader.
            
        Returns
        -------
        inputs :
            A dictionary containing assembled input data.
        """
        # Extract data from batch
        indices = torch.stack([sample["index"] for sample in data])
        X = torch.stack([sample["X"] for sample in data])
        missing_mask = torch.stack([sample["missing_mask"] for sample in data])
        deltas = torch.stack([sample["deltas"] for sample in data])
        timestamps = torch.stack([sample["timestamps"] for sample in data])
        
        # Move to device
        inputs = {
            "X": X.to(self.device),
            "missing_mask": missing_mask.to(self.device),
            "deltas": deltas.to(self.device),
            "timestamps": timestamps.to(self.device),
        }
        
        # Add static features if available
        if "static" in data[0]:
            static = torch.stack([sample["static"] for sample in data])
            inputs["static"] = static.to(self.device)
            
        # Add labels if available (for testing with labels)
        if "y" in data[0]:
            labels = torch.stack([sample["y"] for sample in data])
            inputs["label"] = labels.to(self.device)
            
        return inputs
        
    def fit(
        self,
        train_set: Union[dict, str],
        val_set: Optional[Union[dict, str]] = None,
        file_type: str = "hdf5",
    ) -> dict:
        """Train the classifier on the given data.
        
        Parameters
        ----------
        train_set :
            The dataset for model training, should be a dictionary including keys as 'X' and 'y',
            or a path string locating a data file.
            
        val_set :
            The dataset for model validating, should be a dictionary including keys as 'X' and 'y',
            or a path string locating a data file.
            
        file_type :
            The type of the given file if train_set and val_set are path strings.
            
        Returns
        -------
        self :
            The fitted model.
        """
        # Wrap the data with DatasetForDiffODE
        training_set = DatasetForDiffODE(
            data=train_set,
            return_X_ori=False,
            return_y=True,
            file_type="array" if isinstance(train_set, dict) else file_type,
            rate=0.0,  # No artificial missing for training
            num_nodes=self.num_nodes,
        )
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )
        
        val_loader = None
        if val_set is not None:
            if not isinstance(val_set, str) and "X" not in val_set:
                raise ValueError("val_set must contain 'X' key.")
            val_set = DatasetForDiffODE(
                data=val_set,
                return_X_ori=False,
                return_y=True,
                file_type="array" if isinstance(val_set, dict) else file_type,
                rate=0.0,
                num_nodes=self.num_nodes,
            )
            val_loader = DataLoader(
                val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                collate_fn=collate_fn,
            )
            
        # Get data info for model initialization
        data_info = training_set.get_data_info()
        n_features = data_info["n_features"]
        if self.num_nodes is None:
            self.num_nodes = data_info["num_nodes"]
            
        # Initialize the model
        self.model = _DiffODE(
            n_features=n_features,
            n_classes=self.n_classes,
            seq_len=self.seq_len,
            num_nodes=self.num_nodes,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            time_embed_dim=self.time_embed_dim,
            node_embed_dim=self.node_embed_dim,
            pos_embed_dim=self.pos_embed_dim,
            num_train_timesteps=self.num_train_timesteps,
            beta_start=self.beta_start,
            beta_end=self.beta_end,
            beta_schedule=self.beta_schedule,
            static_dim=self.static_dim,
            class_weight=self.class_weight,
        )
        self.model = self.model.to(self.device)
        self._print_model_size()
        
        # Set up optimizer
        self.optimizer.init_optimizer(self.model.parameters())
        
        # Training loop
        training_logs = self._train_model(training_loader, val_loader)
        
        return training_logs
        
    def predict(
        self,
        test_set: Union[dict, str],
        file_type: str = "hdf5",
        return_latent_vars: bool = False,
    ) -> dict:
        """Make predictions with the trained model.
        
        Parameters
        ----------
        test_set :
            The dataset for model testing, should be a dictionary including keys as 'X',
            or a path string locating a data file.
            
        file_type :
            The type of the given file if test_set is a path string.
            
        return_latent_vars :
            Whether to return latent variables.
            
        Returns
        -------
        result :
            Prediction results in a Python dict form.
        """
        # Wrap the data with DatasetForDiffODE
        test_set = DatasetForDiffODE(
            data=test_set,
            return_X_ori=False,
            return_y=False,
            file_type="array" if isinstance(test_set, dict) else file_type,
            rate=0.0,
            num_nodes=self.num_nodes,
        )
        test_loader = DataLoader(
            test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )
        
        self.model.eval()
        
        predictions = []
        with torch.no_grad():
            for idx, data in enumerate(test_loader):
                inputs = self._assemble_input_for_testing(data)
                results = self.model(inputs, training=False)
                prediction = results["classification_pred"]
                predictions.append(prediction.cpu().detach().numpy())
                
        predictions = np.concatenate(predictions, axis=0)
        
        result = {
            "classification": predictions,
        }
        
        return result
        
    def classify(
        self,
        test_set: Union[dict, str],
        file_type: str = "hdf5",
    ) -> np.ndarray:
        """Classify the given data with the trained model.
        
        Parameters
        ----------
        test_set :
            The dataset for model testing, should be a dictionary including keys as 'X',
            or a path string locating a data file.
            
        file_type :
            The type of the given file if test_set is a path string.
            
        Returns
        -------
        classification :
            Classification results.
        """
        result = self.predict(test_set, file_type)
        classification = result["classification"]
        return classification