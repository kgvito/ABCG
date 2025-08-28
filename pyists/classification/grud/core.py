"""
The core wrapper assembles the submodules of GRU-D classification model
and takes over the forward progress of the algorithm.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pyists.net.modules.grud.backbone import BackboneGRUD


class _GRUD(nn.Module):
    def __init__(
            self,
            n_features: int,
            hidden_size: int,
            n_classes: int,
            dropout: float = 0.0,
            static_dim: int = 0,
            class_weight=None,
    ):
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.n_classes = n_classes
        self.static_dim = static_dim
        self.class_weight = class_weight

        # create models
        self.model = BackboneGRUD(
            n_features=n_features,
            hidden_size=hidden_size,
            dropout=dropout,
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Static feature embedding if static features are provided
        if static_dim > 0:
            self.static_emb = nn.Sequential(
                nn.Linear(static_dim, hidden_size*2),
                nn.Tanh(),
                nn.Linear(hidden_size*2, static_dim)
            )
        
        # Classification head
        self.classifier = nn.Linear(self.hidden_size + static_dim, self.n_classes)

    def forward(self, inputs: dict, training: bool = True) -> dict:
        """Forward processing of GRU-D.

        Parameters
        ----------
        inputs :
            The input data dictionary containing:
            - X: Input tensor with shape [batch_size, seq_len, n_features]
            - missing_mask: Mask tensor with shape [batch_size, seq_len, n_features]
            - deltas: Time gaps tensor with shape [batch_size, seq_len, n_features]
            - seq_len: Sequence lengths with shape [batch_size]
            - empirical_mean: Empirical mean of features with shape [n_features]
            - X_filledLOCF: Input tensor filled with LOCF method (optional)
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
        seq_len = inputs["seq_len"]
        
        # Get empirical mean and LOCF filled data if available
        empirical_mean = inputs.get("empirical_mean", None)
        X_filledLOCF = inputs.get("X_filledLOCF", None)
        
        # Forward through GRU-D backbone
        hidden_state, _ = self.model(X, missing_mask, deltas, empirical_mean, X_filledLOCF)
        
        # Get the last hidden state for each sequence based on sequence length
        batch_size, _, d = hidden_state.size()
        index = (seq_len-1)[:,None,None].repeat((1,1,d))
        hidden_state = torch.gather(hidden_state, 1, index)[:,0,:]
        
        # Apply dropout
        hidden_state = self.dropout(hidden_state)
        
        # Process static features if available
        if self.static_dim > 0 and "static" in inputs:
            static_emb = self.static_emb(inputs['static'])
            hidden_state = torch.cat((hidden_state, static_emb), dim=1)
        
        # Classification prediction
        classification_pred = self.classifier(hidden_state)
        
        # Prepare results
        results = {"classification_pred": classification_pred}

        # If in training mode, calculate loss
        if training and "label" in inputs:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"], weight=self.class_weight)
            results["loss"] = classification_loss

        return results
