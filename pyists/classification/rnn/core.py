"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :core.py

import torch
import torch.nn as nn
from pyists.net.modules.rnn import RNNLayer
from torch.nn import functional as F


class _RNN(nn.Module):
    def __init__(
            self,
            n_features: int,
            d_hidden: int,
            n_classes: int,
            n_layers: int = 1,
            bias: bool = True,
            batch_first: bool = False,
            dropout: float = 0.,
            bidirectional: bool = False,
            rnn_mode: str = 'LSTM',
            static_dim: int = 0,
            class_weight=None,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.static_dim = static_dim
        self.class_weight = class_weight

        self.encoder = RNNLayer(
            n_features,
            d_hidden,
            n_layers,
            bias,
            batch_first,
            dropout,
            bidirectional,
            rnn_mode
        )
        if bidirectional:
            feature_size = 2 * d_hidden
        else:
            feature_size = d_hidden

        self.fc = nn.Sequential(
            nn.Linear(feature_size + static_dim, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, n_classes),
        )

    def forward(self, inputs: dict, training: bool = True) -> dict:
        # RNN encoder processing
        enc_output, h = self.encoder(inputs["X"])

        features = enc_output[:, -1, :]
        if self.static_dim > 0:
            features = torch.cat([features, inputs["static"]], dim=1)
        classification_pred = self.fc(features)
        # classification_pred = torch.softmax(logits, dim=1)

        # ensemble the results as a dictionary for return
        results = {
            "classification_pred": classification_pred,
        }

        # if in training mode, return results with losses
        if training:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"], weight=self.class_weight)
            results["loss"] = classification_loss

        return results
