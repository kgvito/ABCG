"""

"""
# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :core.py

import torch
import torch.nn as nn
from torch.nn import functional as F

from pyists.net.modules.mtsformer.embedding import PositionalEncodingTF
from pyists.net.modules.mtsformer.layer import MTSFormer_Layer


class _MSTFormer(nn.Module):
    def __init__(
            self,
            n_features=1,
            n_hidden=128,
            max_len=215,
            n_layers=4,
            n_classes=2,
            n_head=2,
            dropout=0.2,
            device: str = 'cuda',
            static_dim: int = 0,
            class_weight=None,
    ):
        super().__init__()
        self.max_len = max_len
        self.n_layers = n_layers
        self.device = device
        self.pos_encoder = PositionalEncodingTF(n_features, max_len, 10000, device=device)
        self.n_hidden = n_hidden
        self.Trans_head = MTSFormer_Layer(d_inp=n_features, d_hid=n_hidden, n_head=1, device=device)
        self.Trans_modi_layer = MTSFormer_Layer(d_inp=n_hidden, d_hid=self.n_hidden, n_head=n_head, device=device)
        self.Transformer_encoder = [self.Trans_head] + [self.Trans_modi_layer for _ in range(n_layers - 1)]

        self.mlp = nn.Sequential(nn.Linear(n_hidden * 2 + n_features + static_dim, n_hidden * 3),
                                 nn.BatchNorm1d(n_hidden * 3),
                                 nn.Dropout(dropout),
                                 nn.ReLU(),
                                 nn.Linear(n_hidden * 3, n_classes))

        self.att_enc = nn.Linear(n_features, n_hidden)
        self.sen_enc = nn.Linear(max_len, n_hidden)
        self.tanh_encoder = nn.Sequential(nn.Linear(n_hidden, n_hidden),
                                          nn.Tanh()
                                          )
        self.sigmoid_encoder = nn.Sequential(nn.Linear(n_hidden, n_hidden),
                                             nn.Sigmoid()
                                             )
        self.static_dim = static_dim
        self.class_weight = class_weight

    def forward(self, inputs: dict, training: bool = True) -> dict:
        X, missing_mask, time_steps, seq_len = (inputs["X"], inputs["missing_mask"],
                                                inputs["time_steps"], inputs["seq_len"])

        seq_mask = torch.arange(self.max_len)[None, :] >= (seq_len.cpu()[:, None])
        seq_mask = seq_mask.int().to(self.device).unsqueeze(-1)

        seq_len = seq_len.unsqueeze(-1)
        pe = self.pos_encoder(time_steps)
        data = X
        sensor_data = data.clone().permute(0, 2, 1) + pe.permute(0, 2, 1)
        conv_data = data.clone()

        att_irre = (data == 0).float()
        sensor_irre = (sensor_data == 0).float()
        conv_irre = (data == 0).float()

        att_irre = self.att_enc(att_irre)
        sensor_irre = self.sen_enc(sensor_irre)
        conv_irre, att_irre, sensor_irre = self.Trans_head(conv_irre, att_irre, sensor_irre)

        conv_irre = self.sigmoid_encoder(conv_irre) * self.tanh_encoder(conv_irre)
        att_irre = self.sigmoid_encoder(att_irre) * self.tanh_encoder(att_irre)
        sensor_irre = self.sigmoid_encoder(sensor_irre) * self.tanh_encoder(sensor_irre)

        att_data = data.clone() + pe
        att_data = self.att_enc(att_data)
        sensor_data = self.sen_enc(sensor_data)
        for i in range(self.n_layers):
            conv_data, att_data, sensor_data = self.Transformer_encoder[i](conv_data, att_data, sensor_data)

        conv_data = conv_data + conv_irre
        att_data = att_data + att_irre
        sensor_data = sensor_data + sensor_irre

        conv_data = torch.sum(conv_data * (1 - seq_mask), dim=1) / seq_len
        att_data = torch.sum(att_data * (1 - seq_mask), dim=1) / seq_len
        sensor_data = torch.sum(sensor_data, dim=2) / seq_len

        hidden = torch.cat([conv_data, att_data, sensor_data], dim=1)
        if self.static_dim > 0:
            hidden = torch.cat([hidden, inputs["static"]], dim=1)
        classification_pred = self.mlp(hidden)

        # ensemble the results as a dictionary for return
        results = {
            "classification_pred": classification_pred,
        }

        # if in training mode, return results with losses
        if training:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"], weight=self.class_weight)
            results["loss"] = classification_loss

        return results
