"""
The core wrapper assembles the submodules of DualDynamics imputation model
and takes over the forward progress of the algorithm.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from pyists.net.modules.dual_dynamics.vector_fields import SingleHiddenLayerT
from pyists.net.modules.dual_dynamics import DualDynamics

class _DualDynamics(nn.Module):
    def __init__(
            self,
            input_channels,
            
            hidden_channels,
            num_hidden_layers,
            output_channels,
            n_classes=5,
            input_option='x',
            flow_option='n',
            class_weight=None,
            static_dim=None,
    ):
        super(_DualDynamics, self).__init__()

        self.class_weight = class_weight
        self.static_dim = static_dim
        self.n_classes = n_classes
        
        # 创建向量场函数
        func = SingleHiddenLayerT(input_channels=input_channels, hidden_channels=hidden_channels)

        # 初始化DualDynamics模型
        self.encoder = DualDynamics(
            func=func,
            input_channels=input_channels,
            hidden_channels=hidden_channels,
            num_hidden_layers=num_hidden_layers,
            output_channels=output_channels,
            input_option=input_option,
            flow_option=flow_option
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(output_channels+static_dim, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, n_classes),
        )

    def forward(self, inputs: dict, training: bool = True) -> dict:
        # 从输入字典中提取所需的数据
        times, X, coffes, final_indices = (inputs["times"], inputs["X"], inputs["coffes"], inputs["final_indices"])
        
        # 确保times是一维的
        if times.dim() > 1:
            # 如果times是二维的(批次维度存在)，确保我们只使用一个副本
            # 在DataLoader中，每个批次都会包含相同的times，因为它在每个样本中都是相同的
            # 我们只需要其中一个样本的times
            times = times[0]
        
        # DualDynamics的forward需要这些参数
        hidden = self.encoder(X, times, coffes, final_indices, method="euler")
        if self.static_dim > 0:
            hidden = torch.cat([hidden, inputs["static"]], dim=1)
        
        # 分类
        classification_pred = self.classifier(hidden)
        
        # 组装结果字典
        results = {
            "classification_pred": classification_pred,
        }

        # 如果在训练模式下，计算损失
        if training:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"], weight=self.class_weight)
            results["loss"] = classification_loss

        return results
