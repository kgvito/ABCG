"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :model.py

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from pyists.classification.base import BaseNNClassifier
from pyists.optim.adam import Adam
from pyists.optim.base import Optimizer
from pyists.utils.logging import logger

from .core import _ABCG
from .data import DatasetForABCG



class ABCG(BaseNNClassifier):
    """The PyTorch implementation of the RNN model.

    """

    def __init__(
            self,
            n_features,
            n_steps,
            d_model,
            n_classes,
            n_hidden,
            n_layers,
            n_heads,
            kernel_size,
            stride,
            groups,
            bias,
            activate,
            dropout,
            mamba_layers=2,
            is_ca=True,
            is_gated=True,
            time_activate="sin",
            cnn_type="cbam_multi",
            fusion_type='ISTA+CNN',
            smooth_func="SS",
            smooth_type="fusion",
            static_dim=0,
            time_feature=True,
            class_weight=None,
            label_smoothing=0.1,
            l2_reg=1e-4,
            feature_dropout=0.2,
            noise_level=0.0,
            encoder_type="gru",
            t_embedding_type="enhanced",
            gate_type="attention",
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
        super(ABCG, self).__init__(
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

        self.smooth_func = smooth_func
        self.smooth_type = smooth_type

        # set up the model
        self.model = _ABCG(
            n_features=n_features,
            n_steps=n_steps,
            d_model=d_model,
            n_hidden=n_hidden,
            n_layers=n_layers,
            n_heads=n_heads,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            bias=bias,
            activate=activate,
            dropout=dropout,
            mamba_layers=mamba_layers,
            is_ca=is_ca,
            is_gated=is_gated,
            time_activate=time_activate,
            cnn_type=cnn_type,
            fusion_type=fusion_type,
            device=device,
            n_classes=n_classes,
            time_feature=time_feature,
            static_dim=static_dim,
            class_weight=class_weight,
            label_smoothing=label_smoothing,
            l2_reg=l2_reg,
            feature_dropout=feature_dropout,
            noise_level=noise_level,
            encoder_type=encoder_type,
            t_embedding_type=t_embedding_type,
            gate_type=gate_type,
        )

        self.static_dim = static_dim
        if self.static_dim > 0:
            self.return_static = True
        else:
            self.return_static = False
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
                time_mask,
                delta_t,
                smooth_X,
                static,
                label
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "missing_mask": missing_mask,
                "time_mask": time_mask,
                "smooth_X": smooth_X,
                "delta_t": delta_t,
                "static": static,
                "label": label,
            }
        else:
            (
                indices,
                X,
                time_steps,
                missing_mask,
                time_mask,
                delta_t,
                smooth_X,
                label
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "missing_mask": missing_mask,
                "time_mask": time_mask,
                "smooth_X": smooth_X,
                "delta_t": delta_t,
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
                missing_mask,
                time_mask,
                delta_t,
                smooth_X,
                static,
            ) = self._send_data_to_given_device(data)


            inputs = {
                "X": X,
                "time_steps": time_steps,
                "smooth_X": smooth_X,
                "missing_mask": missing_mask,
                "time_mask": time_mask,
                "delta_t": delta_t,
                "static": static,
            }
        else:
            (
                indices,
                X,
                time_steps,
                missing_mask,
                time_mask,
                delta_t,
                smooth_X,
            ) = self._send_data_to_given_device(data)

            inputs = {
                "X": X,
                "time_steps": time_steps,
                "smooth_X": smooth_X,
                "missing_mask": missing_mask,
                "delta_t": delta_t,
                "time_mask": time_mask,
            }

        return inputs

    def fit(
            self,
            train_set: Union[dict, str],
            val_set: Optional[Union[dict, str]] = None,
            file_type: str = "hdf5",
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
        training_set = DatasetForABCG(train_set, return_y=True, return_static=self.return_static, file_type=file_type, smooth_type=self.smooth_type)
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_loader = None
        if val_set is not None:
            val_set = DatasetForABCG(val_set, return_y=True, file_type=file_type, return_static=self.return_static, smooth_type=self.smooth_type)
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
        Custom method to calculate model parameters for ABCG.
        Avoids thop library issues with Conv1d layers in the complex architecture.
        """
        from torch.utils.data import DataLoader
        
        # Create a data loader to get a sample for model initialization
        training_loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
        )
        self.model.eval()
        
        # Get the first batch to ensure model is properly initialized
        inputs = next(iter(training_loader))
        inputs = self._assemble_input_for_training(inputs)
        
        # Perform a forward pass to initialize any dynamic components
        with torch.no_grad():
            try:
                _ = self.model(inputs, training=False)
            except Exception as e:
                logger.warning(f"模型初始化前向传播失败: {e}")
        
        # Calculate total parameters after model is fully initialized
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.params = round(total_params / 1e6, 2)
        
        # Set FLOPs to 0 since thop has compatibility issues with this architecture
        self.flops = 0.0
        
        logger.info(f"Model Parameters: {self.params}M Parameters (FLOPs calculation skipped due to thop compatibility issues).")

    def predict(
            self,
            test_set: Union[dict, str],
            file_type: str = "hdf5",
    ) -> dict:
        self.model.eval()  # set the model as eval status to freeze it.
        test_set = DatasetForABCG(
            test_set,
            return_y=False,
            file_type=file_type,
            return_static=self.return_static,
            smooth_type=self.smooth_type,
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
