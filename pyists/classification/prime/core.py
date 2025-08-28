"""
The core wrapper assembles the submodules of PatchTST imputation model
and takes over the forward progress of the algorithm.
"""
import torch
import torch.nn as nn

from pyists.net.modules.timebert import TimeBERT, TimeBERTConfig
import torch.nn.functional as F


class _Prime(nn.Module):
    def __init__(
            self,
            input_dim: int,
            n_classes: int,
            pretrain_tasks: str = None,
            cls_query: torch.Tensor = torch.linspace(0, 1., 128),
            hidden_size: int = 16,
            embed_time: int = 16,
            num_heads: int = 1,
            learn_emb: bool = True,
            freq: float = 10.,
            pooling: str = 'ave',
            classify_pertp: bool = False,
            max_length: int = 128,
            dropout: float = 0.3,
            temp: float = 0.05,
            switch_keys=None,
            static_dim: int = 0,
            class_weight=None,
    ):
        super(_Prime, self).__init__()
        self.static_dim = static_dim
        self.class_weight = class_weight

        self.encoder = TimeBERT(TimeBERTConfig(
            input_dim=input_dim,
            pretrain_tasks=pretrain_tasks,
            cls_query=cls_query,
            hidden_size=hidden_size,
            embed_time=embed_time,
            num_heads=num_heads,
            learn_emb=learn_emb,
            freq=freq,
            pooling=pooling,
            classify_pertp=classify_pertp,
            max_length=max_length,
            dropout=dropout,
            temp=temp,
            switch_keys=switch_keys
        ))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size+static_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_classes)
        )

    def forward(self, inputs: dict, training: bool = True) -> dict:
        X, time_steps, missing_mask = (inputs["X"], inputs["time_steps"], inputs["missing_mask"])
        features = self.encoder(X, time_steps, mask=missing_mask)
        hidden = features["cls_pooling"]
        if self.static_dim > 0:
            hidden = torch.cat([hidden, inputs["static"]], dim=1)
        classification_pred = self.classifier(hidden)

        # ensemble the results as a dictionary for return
        results = {
            "classification_pred": classification_pred,
        }

        # if in training mode, return results with losses
        if training:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"], weight=self.class_weight)
            results["loss"] = classification_loss

        return results
