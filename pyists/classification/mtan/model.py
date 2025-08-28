#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
mTAN Encoder-Decoder Classification Model

This module implements the full encoder-decoder version of mTAN for classification tasks,
corresponding to the tan_classification.py in the original mTAN repository.
This version supports both "enc" (encoder-only) and "enc_dec" (encoder-decoder) modes.
In "enc_dec" mode, it uses both reconstruction loss and classification loss.
"""

# @FileName  :tan_model.py

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from pyists.classification.base import BaseNNClassifier
from pyists.classification.mtan.data import DatasetForMtan
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer
from .core import _MtanEncClassifier, _MtanEncDecClassifier


class MtanClassifier(BaseNNClassifier):
    """mTAN Classifier with Encoder-Decoder Support

    This class implements both encoder-only and encoder-decoder versions of mTAN
    for classification tasks. It supports two modes:
    - "enc": Encoder-only mode (similar to tanenc_classification.py)
    - "enc_dec": Encoder-decoder mode (similar to tan_classification.py)

    Args:
        n_features (int): Number of input features
        mode (str): Model mode, either "enc" or "enc_dec". Default: "enc"
        rec_hidden (int): Hidden dimension for encoder. Default: 32
        gen_hidden (int): Hidden dimension for decoder. Default: 50
        latent_dim (int): Latent dimension. Default: 32
        n_classes (int): Number of output classes. Default: 2
        n_heads (int): Number of attention heads. Default: 1
        embed_time (int): Time embedding dimension. Default: 128
        query (torch.Tensor): Query tensor for attention. Default: torch.linspace(0, 1., 128)
        learn_emb (bool): Whether to learn time embeddings. Default: False
        freq (float): Frequency parameter for time embedding. Default: 10.0
        encoder_type (str): Type of encoder ('mtan_enc' or 'mtan_enc_activity'). Default: 'mtan_enc'
        k_iwae (int): Number of IWAE samples for encoder-decoder mode. Default: 10
        alpha (float): Weight for classification loss in encoder-decoder mode. Default: 100.0
        kl_coef (float): KL divergence coefficient. Default: 1.0
        batch_size (int): Batch size. Default: 50
        epochs (int): Number of training epochs. Default: 2000
        patience (Optional[int]): Early stopping patience. Default: None
        optimizer (Optional[Optimizer]): Optimizer. Default: Adam()
        num_workers (int): Number of data loader workers. Default: 0
        device (Optional[Union[str, torch.device, list]]): Device. Default: None
        saving_path (str): Path to save model. Default: None
        model_saving_strategy (Optional[str]): Model saving strategy. Default: "best"
        verbose (bool): Whether to print verbose output. Default: True
    """

    def __init__(
        self,
        n_features: int,
        mode: str = "enc",
        rec_hidden: int = 32,
        gen_hidden: int = 50,
        latent_dim: int = 32,
        n_classes: int = 2,
        n_heads: int = 1,
        embed_time: int = 128,
        query: torch.Tensor = torch.linspace(0, 1.0, 128),
        learn_emb: bool = False,
        freq: float = 10.0,
        encoder_type: str = "mtan_enc",
        k_iwae: int = 10,
        alpha: float = 100.0,
        static_dim: int = 0,
        batch_size: int = 50,
        epochs: int = 2000,
        patience: Optional[int] = None,
        optimizer: Optional[Optimizer] = Adam(),
        num_workers: int = 0,
        device: Optional[Union[str, torch.device, list]] = None,
        saving_path: str = None,
        model_saving_strategy: Optional[str] = "best",
        verbose: bool = True,
        dropout: float = 0.0,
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

        assert mode in [
            "enc",
            "enc_dec",
        ], f"Mode must be 'enc' or 'enc_dec', got {mode}"

        self.n_features = n_features
        self.mode = mode
        self.rec_hidden = rec_hidden
        self.gen_hidden = gen_hidden
        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.n_heads = n_heads
        self.embed_time = embed_time
        self.query = query
        self.learn_emb = learn_emb
        self.freq = freq
        self.encoder_type = encoder_type
        self.k_iwae = k_iwae
        self.alpha = alpha
        self.dropout = dropout
        self.static_dim = static_dim

        # Set up the model based on mode
        if self.mode == "enc":
            self.model = _MtanEncClassifier(
                n_features=self.n_features,
                rec_hidden=self.rec_hidden,
                n_classes=self.n_classes,
                n_heads=self.n_heads,
                embed_time=self.embed_time,
                query=self.query,
                static_dim=self.static_dim,
                learn_emb=self.learn_emb,
                freq=self.freq,
                encoder_type=self.encoder_type,
                device=str(self.device),
                dropout=self.dropout,
            )
        else:  # enc_dec mode
            self.model = _MtanEncDecClassifier(
                n_features=self.n_features,
                rec_hidden=self.rec_hidden,
                gen_hidden=self.gen_hidden,
                latent_dim=self.latent_dim,
                n_classes=self.n_classes,
                n_heads=self.n_heads,
                embed_time=self.embed_time,
                query=self.query,
                learn_emb=self.learn_emb,
                freq=self.freq,
                k_iwae=self.k_iwae,
                alpha=self.alpha,
                static_dim=self.static_dim,
                device=str(self.device),
                dropout=self.dropout,
            )

        self._send_model_to_given_device()
        self._print_model_size()

        # set up the optimizer
        self.optimizer = optimizer
        self.optimizer.init_optimizer(self.model.parameters())

    def _assemble_input_for_training(self, data: list) -> dict:
        if self.static_dim > 0:
            indices, X, missing_mask, time_steps, static, label = (
                self._send_data_to_given_device(data)
            )
            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "time_steps": time_steps,
                "static": static,
                "label": label,
            }
        else:
            indices, X, missing_mask, time_steps, label = (
                self._send_data_to_given_device(data)
            )
            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "time_steps": time_steps,
                "label": label,
            }

        return inputs

    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        if self.static_dim > 0:
            indices, X, missing_mask, time_steps, static = (
                self._send_data_to_given_device(data)
            )
            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "time_steps": time_steps,
                "static": static,
            }
        else:
            indices, X, missing_mask, time_steps = self._send_data_to_given_device(data)
            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "time_steps": time_steps,
            }

        return inputs

    def fit(
        self,
        train_set: Union[DatasetForMtan, dict],
        val_set: Optional[Union[DatasetForMtan, dict]] = None,
    ) -> None:
        """Train the model"""
        # Convert dict to DatasetForMtan if needed
        if isinstance(train_set, dict):
            train_set = DatasetForMtan(
                data=train_set,
                return_time_step=True,
                return_y=True,
                file_type="hdf5",
                return_static=True if self.static_dim > 0 else False,
            )

        if val_set is not None and isinstance(val_set, dict):
            val_set = DatasetForMtan(
                data=val_set,
                return_time_step=True,
                return_y=True,
                file_type="hdf5",
                return_static=True if self.static_dim > 0 else False,
            )

        # Wrap datasets with DataLoader
        training_loader = DataLoader(
            train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

        val_loader = None
        if val_set is not None:
            val_loader = DataLoader(
                val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )

        # Step 2: calculate the number of model parameters and FLOPs
        self._get_model_flops_and_params(train_set)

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
        test_set = DatasetForMtan(
            data=test_set,
            return_time_step=True,
            return_y=False,
            file_type="hdf5",
            return_static=True if self.static_dim > 0 else False,
        )
        test_loader = DataLoader(
            test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
        classification_collector = []
        reconstruction_collector = [] if self.mode == "enc_dec" else None

        with torch.no_grad():
            for idx, data in enumerate(test_loader):
                inputs = self._assemble_input_for_testing(data)
                results = self.model.forward(inputs, training=False)
                prediction = results["classification_pred"]
                classification_collector.append(prediction)

                if self.mode == "enc_dec" and "reconstruction_pred" in results:
                    reconstruction = results["reconstruction_pred"]
                    reconstruction_collector.append(reconstruction)

        classification = torch.cat(classification_collector).cpu().detach().numpy()
        result_dict = {
            "classification": classification,
        }

        if reconstruction_collector is not None:
            reconstruction = torch.cat(reconstruction_collector).cpu().detach().numpy()
            result_dict["reconstruction"] = reconstruction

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
