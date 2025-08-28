"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :core.py

import torch
import torch.nn as nn
from pyists.net.modules.saits import SaitsEmbedding
from pyists.net.modules.transformer import TransformerEncoder
from torch.nn import functional as F


class _Transformer(nn.Module):
    def __init__(
            self,
            n_steps: int,
            n_features: int,
            n_classes: int,
            n_layers: int,
            d_model: int,
            n_heads: int,
            d_k: int,
            d_v: int,
            d_ffn: int,
            dropout: float,
            attn_dropout: float,
            class_weight=None,
            static_dim=0,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.class_weight = class_weight
        self.static_dim = static_dim

        self.saits_embedding = SaitsEmbedding(
            n_features * 2,
            d_model,
            with_pos=True,
            n_max_steps=n_steps,
            dropout=dropout,
        )
        self.encoder = TransformerEncoder(
            n_layers,
            d_model,
            n_heads,
            d_k,
            d_v,
            d_ffn,
            dropout,
            attn_dropout,
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        if static_dim > 0:
            d_model = d_model + static_dim
        self.mlp_static = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, n_classes),
        )
    def forward(self, inputs: dict, training: bool = True) -> dict:
        X, missing_mask = inputs["X"], inputs["missing_mask"]

        # apply the SAITS embedding strategy, concatenate X and missing mask for input
        input_X = self.saits_embedding(X, missing_mask)

        # Transformer encoder processing
        enc_output, _ = self.encoder(input_X)
        enc_output = self.avg_pool(enc_output.permute(0, 2, 1)).squeeze(-1)
        features = enc_output.view(enc_output.size(0), -1)
        if self.static_dim > 0:
            features = torch.cat([features, inputs["static"]], dim=1)
        # project the representation from the d_model-dimensional space to the original data space for output
        classification_pred = self.mlp_static(features)

        # ensemble the results as a dictionary for return
        results = {
            "classification_pred": classification_pred,
        }

        # if in training mode, return results with losses
        if training:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"], weight=self.class_weight)
            results["loss"] = classification_loss

        return results
