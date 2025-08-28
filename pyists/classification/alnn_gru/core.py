"""
The core wrapper assembles the submodules of ALNN-GRU classification model
and takes over the forward progress of the algorithm.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pyists.net.modules.alnn_gru.layers import ALNN_GRU


class _ALNN_GRU(nn.Module):
    def __init__(
            self,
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
    ):
        super().__init__()
        self.n_features = n_features
        self.n_classes = n_classes
        self.static_dim = static_dim
        self.class_weight = class_weight
        self.max_time = max_time
        self.init_time = init_time
        self.time_interval = time_interval
        self.type_distance = type_distance
        self.gru_unit = gru_unit

        # create models
        self.model = ALNN_GRU(
            init_time=init_time,
            max_time=max_time,
            time_interval=time_interval,
            type_distance=type_distance,
            gru_unit=gru_unit,
            gru_dropout=gru_dropout,
            pseudo_latent_dropout=pseudo_latent_dropout,
        )
        
        # Static feature embedding if static features are provided
        if static_dim > 0:
            self.static_emb = nn.Sequential(
                nn.Linear(static_dim, gru_unit*2),
                nn.Tanh(),
                nn.Linear(gru_unit*2, static_dim)
            )
            # Update classifier to include static features
            self.classifier = nn.Linear(gru_unit + static_dim, n_classes)
        else:
            # Base classifier
            self.classifier = nn.Linear(gru_unit, n_classes)

    def forward(self, inputs: dict, training: bool = True) -> dict:
        """Forward processing of ALNN-GRU.

        Parameters
        ----------
        inputs :
            The input data dictionary containing:
            - X: Input tensor with shape [batch_size, seq_len, n_features]
            - missing_mask: Mask tensor with shape [batch_size, seq_len, n_features]
            - deltas: Time gaps tensor with shape [batch_size, seq_len, n_features]
            - timestamps: Timestamps tensor with shape [batch_size, seq_len, n_features]
            - static: Static features (optional)
            - label: Classification labels (optional, only used during training)

        training :
            Whether in training mode.

        Returns
        -------
        dict,
            A dictionary includes all results.
        """
        # Extract inputs
        X = inputs["X"]
        missing_mask = inputs["missing_mask"]
        deltas = inputs["deltas"]
        timestamps = inputs["timestamps"]
        
        # Forward through ALNN-GRU backbone
        hidden_state = self.model((X, timestamps, missing_mask, deltas), training)
        
        # Process static features if available and static_dim > 0
        if self.static_dim > 0 and "static" in inputs:
            static_emb = self.static_emb(inputs['static'])
            
            # Check if shapes are compatible for concatenation
            if hidden_state.shape[0] != static_emb.shape[0]:
                # Skip concatenation if batch dimensions don't match
                pass
            else:
                # Concatenate GRU output with static features
                hidden_state = torch.cat((hidden_state, static_emb), dim=1)
        
        # Classification prediction
        classification_pred = self.classifier(hidden_state)
        
        # Prepare results
        results = {"classification_pred": classification_pred}

        # If in training mode and labels are provided, calculate loss
        if training and "label" in inputs:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"], weight=self.class_weight)
            results["loss"] = classification_loss

        return results