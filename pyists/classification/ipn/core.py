"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :core.py

import torch
import torch.nn as nn

from pyists.net.modules.ipn.layer import InterpNet
from torch.nn import functional as F


class _InterpNet(nn.Module):
    def __init__(
            self,
            n_features,
            n_steps,
            ref_points: int = 128,
            hours_look_ahead: int = 100,
            hid: int = 128,
            n_classes: int = 2,
            static_dim: int = 0,
            class_weight=None,
    ):
        super(_InterpNet, self).__init__()

        self.static_dim = static_dim
        self.class_weight = class_weight
        self.num_features = n_features  # 保存特征数量

        self.encoder = InterpNet(
            n_features=n_features,
            n_steps=n_steps,
            ref_points=ref_points,
            hours_look_ahead=hours_look_ahead,
            hid=hid,
        )

        # 全连接层，将 GRU 的隐藏状态映射到1维输出
        self.fc = nn.Linear(hid + static_dim, n_classes)

    def forward(self, inputs: dict, training: bool = True) -> dict:
        # RNN encoder processing
        data = inputs["data"]

        # 获取主输出和辅助输出
        hidden, aux_output = self.encoder(data)
        
        if self.static_dim > 0:
            hidden = torch.cat((hidden, inputs["static"]), dim=1)
        classification_pred = self.fc(hidden)

        # ensemble the results as a dictionary for return
        results = {
            "classification_pred": classification_pred,
            "aux_output": aux_output
        }

        # if in training mode, return results with losses
        if training:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"], weight=self.class_weight)
            
            # 如果数据中有原始值，可以计算重构损失
            if "original_data" in inputs:
                # 自定义重构损失，类似于原始实现中的customloss
                # 这里简化为MSE损失，您可以根据需要实现更复杂的损失函数
                recon_loss = F.mse_loss(aux_output, inputs["original_data"], reduction='none')
                # 使用mask处理缺失值
                m1 = inputs["data"][:, self.num_features:2*self.num_features, :]
                m2 = 1 - inputs["data"][:, 3*self.num_features:4*self.num_features, :]
                mask = m1 * m2
                recon_loss = recon_loss * mask
                recon_loss = recon_loss.sum() / mask.sum().clamp(min=1.0)
                
                # 组合两种损失
                results["loss"] = classification_loss + recon_loss
                results["recon_loss"] = recon_loss
            else:
                results["loss"] = classification_loss
                
        return results
