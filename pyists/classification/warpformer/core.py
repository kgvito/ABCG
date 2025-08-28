"""

"""
import torch
# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :core.py

import torch.nn as nn
import torch.nn.functional as F

from pyists.net.modules.warpformer.model import Hie_Encoder, Classifier


class _Warpformer_Classifier(nn.Module):
    def __init__(
            self,
            n_features: int = 23,
            n_classes: int = 2,
            d_model: int = 16,
            n_hidden: int = 32,
            n_layers: int = 3,
            n_head: int = 3,
            d_k: int = 8,
            d_v: int = 8,
            dropout: float = 0.0,
            task: str = 'nan',
            warp_num: str = None,
            median_len: int = 50,
            full_attn: bool = True,
            hourly: bool = True,
            remove_rep: str = None,
            input_only: bool = True,
            dec_only: bool = True,
            warpfunc: str = 'l2',
            warpact: str = 'relu',
            nonneg_trans: str = 'sigmoid',
            only_down: bool = True,
            device: str = 'cuda',
            class_weight=None,
            static_dim: int = 0,
    ):
        super(_Warpformer_Classifier, self).__init__()

        self.class_weight = class_weight
        self.static_dim = static_dim

        if warp_num is not None:
            warp_num = [float(i) for i in warp_num.split("_")]

            if warp_num[-1] > 3:
                warp_num = [int(i) for i in warp_num]
            else:
                warp_num = [int(i * median_len) for i in warp_num]
        else:
            warp_num = []

        self.encoder = Hie_Encoder(
            num_types=n_features,
            d_model=d_model,
            d_inner=n_hidden,
            n_layers=n_layers,
            n_head=n_head,
            d_k=d_k, d_v=d_v,
            dropout=dropout,
            task=task,
            warp_num=warp_num,
            full_attn=full_attn,
            hourly=hourly,
            remove_rep=remove_rep,
            input_only=input_only,
            dec_only=dec_only,
            warpfunc=warpfunc,
            warpact=warpact,
            nonneg_trans=nonneg_trans,
            only_down=only_down,
            device=device
        )
        if self.static_dim > 0:
            d_in = d_model + self.static_dim
        else:
            d_in = d_model
        self.classifier = Classifier(d_in, n_features, n_classes)

    def forward(self, inputs: dict, training: bool = True) -> dict:
        """
        :param inputs:
        :param training:
        :return:
        """
        event_time = inputs['time_steps']
        event_value = inputs['X']
        non_pad_mask = inputs['missing_mask']
        tau = inputs['tau']
        return_almat = False

        z0 = self.encoder(event_time, event_value, non_pad_mask, tau, return_almat)

        if self.static_dim > 0:
            z0 = torch.cat((z0, inputs['static']), dim=1)
        classification_pred = self.classifier(z0)

        # ensemble the results as a dictionary for return
        results = {
            "classification_pred": classification_pred,
        }

        # if in training mode, return results with losses
        if training:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"],ignore_index=-1, reduction='none', weight=self.class_weight)
            results["loss"] = classification_loss

        return results
