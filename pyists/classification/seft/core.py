"""
SeFT模型的PyTorch实现。
"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :core.py

import torch
import torch.nn as nn
from pyists.net.modules.seft.layer import DeepSetAttentionModel
from torch.nn import functional as F


class _SeFT(nn.Module):
    def __init__(
            self,
            n_classes,
            n_features,
            output_dims=64,
            n_phi_layers=3,
            phi_width=32,
            n_psi_layers=2,
            psi_width=64,
            dot_prod_dim=128,
            n_heads=4,
            max_timescale=100.0,
            n_positional_dims=4,
            static_dim=0,
            n_modalities=None,
            class_weight=None,
    ):
        super(_SeFT, self).__init__()

        self.class_weight = class_weight
        self.static_dim = static_dim
        self.n_classes = n_classes
        self.n_modalities = n_modalities if n_modalities is not None else n_features

        # 主编码器
        self.encoder = DeepSetAttentionModel(
            n_features=n_features,
            n_classes=output_dims,  # 编码器输出维度，不是类别数
            n_phi_layers=n_phi_layers,
            phi_width=phi_width,
            n_psi_layers=n_psi_layers,
            psi_width=psi_width,
            dot_prod_dim=dot_prod_dim,
            n_heads=n_heads,
            max_timescale=max_timescale,
            n_positional_dims=n_positional_dims,
            n_modalities=self.n_modalities,
        )

        # 静态特征编码器（如果有）
        if static_dim > 0:
            self.static_encoder = nn.Sequential(
                nn.Linear(static_dim, phi_width),
                nn.LayerNorm(phi_width),
                nn.ReLU(),
                nn.Linear(phi_width, output_dims)
            )
            d_in = output_dims * 2  # 时序特征+静态特征
        else:
            self.static_encoder = None
            d_in = output_dims

        # 分类层
        self.classifier = nn.Sequential(
            nn.Linear(d_in, psi_width),
            nn.LayerNorm(psi_width),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(psi_width, n_classes)
        )

    def forward(self, inputs: dict, training: bool = True) -> dict:
        # 解析输入
        time_steps = inputs["time_steps"]
        values = inputs["X"]
        lengths = inputs["lengths"]
        
        # 获取可能存在的测量类型（对应TensorFlow版本中的measurements）
        measurements = inputs.get("measurements", None)

        # 时序编码处理 - 传递measurements参数
        hidden = self.encoder(time_steps, values, lengths, measurements)
        
        # 处理静态特征（如果有）
        if self.static_dim > 0 and "static" in inputs:
            static_encoded = self.static_encoder(inputs["static"])
            hidden = torch.cat([hidden, static_encoded], dim=-1)

        # 分类预测
        classification_pred = self.classifier(hidden)

        # 组装结果
        results = {
            "classification_pred": classification_pred,
            "hidden": hidden  # 返回隐藏层表示，便于后续分析
        }

        # 如果在训练模式，计算并返回损失
        if training and "label" in inputs:
            classification_loss = F.cross_entropy(
                classification_pred, 
                inputs["label"].long(), 
                weight=self.class_weight
            )
            results["loss"] = classification_loss

        return results
