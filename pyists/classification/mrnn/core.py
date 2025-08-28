"""
The core wrapper assembles the submodules of M-RNN imputation model
and takes over the forward progress of the algorithm.
"""
import torch
import torch.nn as nn

from pyists.net.modules.mrnn import MRNNClassifier
import torch.nn.functional as F


class _MRNN(nn.Module):
    def __init__(
            self,
            n_steps,
            n_features,
            rnn_hidden_size,
            n_classes,
            n_layers,
            static_dim=0,
            class_weight=None,
    ):
        super().__init__()
        self.static_dim = static_dim
        self.class_weight = class_weight

        self.backbone = MRNNClassifier(
            n_steps,
            n_features,
            rnn_hidden_size,
            n_layers
        )

        self.classifier = nn.Linear(n_features * n_steps + static_dim, n_classes)

    def forward(self, inputs: dict, training: bool = True) -> dict:
        hidden = self.backbone(inputs)
        if self.static_dim > 0:
            hidden = torch.cat([hidden, inputs["static"]], dim=1)
        classification_pred = self.classifier(hidden)
        results = {"classification_pred": classification_pred}

        # if in training mode, return results with losses
        if training:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"], weight=self.class_weight)
            results["loss"] = classification_loss

        return results
