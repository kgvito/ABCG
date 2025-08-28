"""
The core wrapper assembles the submodules of Raindrop classification model
and takes over the forward progress of the algorithm.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pyists.net.modules.timecheat.models.model import BackBone


class _TimeCheat(nn.Module):
    def __init__(
        self,
        channels,
        n_classes,
        obs: int = 128,
        attn_head: int = 4,
        latent_dim: int = 128,
        n_layers: int = 2,
        ref_points: int = 128,
        n_patches: int = 8,
        dropout: float = 0.1,
        former_factor: int = 1,
        former_dff: int = 256,
        former_output_attention: bool = False,
        former_layers: int = 3,
        former_heads: int = 8,
        former_activation: str = "gelu",
        static_dim: int = 0,
        class_weight=None,
    ):
        super().__init__()

        # 保存关键参数为类属性
        self.channels = channels
        self.n_classes = n_classes
        self.obs = obs
        self.attn_head = attn_head
        self.latent_dim = latent_dim
        self.n_layers = n_layers
        self.ref_points = ref_points
        self.n_patches = n_patches
        self.static_dim = static_dim
        self.class_weight = class_weight

        self.backbone = BackBone(
            channels=channels,
            obs=obs,
            attn_head=attn_head,
            latent_dim=latent_dim,
            n_layers=n_layers,
            ref_points=ref_points,
            n_patches=n_patches,
            dropout=dropout,
            former_factor=former_factor,
            former_dff=former_dff,
            former_output_attention=former_output_attention,
            former_layers=former_layers,
            former_heads=former_heads,
            former_activation=former_activation,
        )

        self.dropout = nn.Dropout(dropout)
        self.flatten = nn.Flatten(start_dim=-2)
        self.pj_dropout = nn.Dropout(dropout)
        self.ref_points = torch.linspace(0, 1 * obs, ref_points).reshape(n_patches, -1)

        if static_dim > 0:
            self.projection = nn.Linear(
                self.n_patches * self.ref_points.size(-1) * channels + static_dim,
                n_classes,
            )
        else:
            self.projection = nn.Linear(
                self.n_patches * self.ref_points.size(-1) * channels, n_classes
            )

    def forward(self, inputs, training=True):
        X, mask, time_steps = (
            inputs["X"],
            inputs["missing_mask"],
            inputs["time_steps"],
        )
        device = X.device
        batch_size = X.shape[1]

        hidden = self.backbone(
            X,
            mask,
            time_steps,
        )

        hidden = self.dropout(self.flatten(hidden).reshape(hidden.shape[0], -1))

        if self.static_dim > 0:
            static = inputs["static"]
            hidden = torch.cat([hidden, static], dim=-1)

        classification_pred = self.projection(hidden)

        results = {"classification_pred": classification_pred}

        # if in training mode, return results with lossesc
        if training:
            classification_loss = F.cross_entropy(
                classification_pred, inputs["label"], weight=self.class_weight
            )
            results["loss"] = classification_loss

        return results
