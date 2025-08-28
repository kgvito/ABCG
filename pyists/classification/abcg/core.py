"""
The core wrapper assembles the submodules of PatchTST imputation model
and takes over the forward progress of the algorithm.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from pyists.net.modules.abcg.encoder_layer import ABCG


class Classifier(nn.Module):
    def __init__(
        self,
        d_model,
        n_steps,
        static_dim,
        n_classes,
        dropout=0.2,
        fusion_type="ISTA+CNN",
        activate="gelu",
    ):
        super().__init__()
        self.avg_pools = nn.AdaptiveAvgPool1d(1)
        self.max_pools = nn.AdaptiveMaxPool1d(1)

        self.fusion_type = fusion_type
        if fusion_type == "ISTA+CNN":
            in_dim = d_model * 4 + static_dim
        elif fusion_type == "ISTA":
            in_dim = d_model * 2 + static_dim
        elif fusion_type == "CNN":
            in_dim = d_model * 2 + static_dim
        else:
            assert False, "Invalid fusion type"

        # Add more Dropout layers and stronger regularization
        self.fc = nn.Sequential(
            nn.Dropout(dropout),  # Enable Dropout
            nn.BatchNorm1d(in_dim),  # Add BatchNorm
            nn.Linear(in_dim, d_model),
            # nn.GELU() if activate == 'gelu' else nn.ReLU(),
            # nn.Dropout(dropout),  # Add Dropout
            # nn.Linear(d_model*2, d_model),
            nn.GELU() if activate == "gelu" else nn.ReLU(),
            nn.Linear(d_model, n_classes),
        )

        # Initialize weights to reduce overfitting
        self._init_weights()

    def _init_weights(self):
        """Initialize weights, use smaller initial values to reduce overfitting"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # use smaller standard deviation to initialize weights
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="linear")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, static):
        if self.fusion_type == "ISTA+CNN" or self.fusion_type == "ISTA":
            x = x.permute(0, 2, 1)  # [B,D,L]
        elif self.fusion_type == "CNN":
            pass
        else:
            assert False, "Invalid fusion type"
        
        avg_x = self.avg_pools(x).squeeze(dim=-1)
        max_x = self.max_pools(x).squeeze(dim=-1)
        # x: [B,L,D]
        if static is not None:
            hidden = torch.cat([avg_x, max_x, static], dim=-1)
        else:
            hidden = torch.cat([avg_x, max_x], dim=-1)

        return self.fc(hidden)


class Classifier_Multi(nn.Module):
    def __init__(
        self,
        d_model,
        n_steps,
        static_dim,
        n_classes,
        dropout=0.2,
        fusion_type="ISTA+CNN",
        activate="gelu",
    ):
        super().__init__()
        if fusion_type == "ISTA+CNN":
            in_dim = d_model * 2 * n_steps + static_dim
        elif fusion_type == "ISTA":
            in_dim = d_model * n_steps + static_dim
        elif fusion_type == "CNN":
            in_dim = d_model * n_steps + static_dim
        else:
            assert False, "Invalid fusion type"

        # Add more Dropout layers and stronger regularization
        self.fc = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU() if activate == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU() if activate == "gelu" else nn.ReLU(),  # add GELU activation function
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

        # Initialize weights to reduce overfitting
        self._init_weights()

    def _init_weights(self):
        """Initialize weights, use smaller initial values to reduce overfitting"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # use smaller standard deviation to initialize weights
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="linear")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, static):
        x = x.view(x.size(0), -1)
        if static is not None:
            x = torch.cat([x, static], dim=-1)

        return self.fc(x)


class _ABCG(nn.Module):
    def __init__(
        self,
        n_features,
        n_steps,
        d_model,
        n_classes,
        n_hidden,
        n_layers,
        n_heads,
        kernel_size,
        stride,
        groups,
        bias,
        activate,
        dropout,
        mamba_layers=2,
        is_ca=True,
        is_gated=True,
        time_feature=True,
        noise_level=0.0,
        time_activate="sin",
        cnn_type="cbam_multi",
        fusion_type="ISTA+CNN",
        static_dim=0,
        device="cuda",
        class_weight=None,
        label_smoothing=0.1,
        l2_reg=1e-4,  # add L2 regularization parameter
        feature_dropout=0.2,  # feature-level Dropout
        encoder_type="gru",
        t_embedding_type="enhanced",
        gate_type="attention",
    ):
        super(_ABCG, self).__init__()

        self.label_smoothing = label_smoothing
        self.l2_reg = l2_reg
        self.feature_dropout = feature_dropout

        # add feature-level Dropout
        self.feature_dropout_layer = nn.Dropout1d(feature_dropout)

        self.encoder = ABCG(
            n_features=n_features,
            n_steps=n_steps,
            d_model=d_model,
            n_hidden=n_hidden,
            n_layers=n_layers,
            n_heads=n_heads,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            bias=bias,
            activate=activate,
            dropout=dropout,
            mamba_layers=mamba_layers,
            is_ca=is_ca,
            is_gated=is_gated,
            time_activate=time_activate,
            cnn_type=cnn_type,
            fusion_type=fusion_type,
            device=device,
            time_feature=time_feature,
            encoder_type=encoder_type,
            t_embedding_type=t_embedding_type,
            gate_type=gate_type,
        )

        self.class_weight = class_weight

        self.n_heads = n_heads
        self.device = device
        self.static_dim = static_dim
        self.dropout = nn.Dropout(dropout)
        self.noise_level = noise_level

        self.static_embedding = nn.Linear(static_dim, d_model)

        # self.avgpool = nn.AdaptiveAvgPool1d(1)
        if n_features == 1:
            self.classifier = Classifier(
                d_model, n_steps, d_model, n_classes, dropout, fusion_type, activate
            )
        else:
            print("Using Classifier_Multi")
            self.classifier = Classifier_Multi(
                d_model, n_steps, d_model, n_classes, dropout, fusion_type, activate
            )

    def forward(self, inputs: dict, training: bool = True) -> dict:
        X, time_steps, fit_x, missing_mask, time_mask = (
            inputs["X"],
            inputs["time_steps"],
            inputs["smooth_X"],
            inputs["missing_mask"],
            inputs["time_mask"],
        )

        # if training, add random noise to X and time_steps
        if training:
            # use a more suitable noise level
            noise_scale = self.noise_level  # reduce noise level
            X = X + torch.randn_like(X) * noise_scale * torch.std(X)
            time_steps = (
                time_steps + torch.randn_like(time_steps) * self.noise_level * 0.1
            )

        if time_mask is None:
            time_mask = torch.ones_like(time_steps).unsqueeze(2)  # [b, L, 1]

        attn_mask = torch.matmul(
            missing_mask, missing_mask.transpose(-1, -2)
        ).repeat_interleave(self.n_heads, dim=0)

        out, attn = self.encoder(
            X, time_steps, fit_x, attn_mask=attn_mask, time_mask=time_mask
        )

        # # apply LayerNorm and Dropout
        # out = self.dropout(out)

        if self.static_dim > 0:
            static_emb = self.static_embedding(inputs["static"])
        else:
            static_emb = None

        classification_pred = self.classifier(out, static_emb)

        results = {
            "classification_pred": classification_pred,
        }

        # if in training mode, return results with losses
        if training:
            # use label smoothing technique to improve generalization performance
            classification_loss = F.cross_entropy(
                classification_pred,
                inputs["label"],
                weight=self.class_weight,
                label_smoothing=self.label_smoothing  # enable label smoothing
            )

            # add L2 regularization
            l2_reg_loss = 0.0
            for param in self.parameters():
                l2_reg_loss += torch.norm(param, p=2)

            # add regularization loss
            results["loss"] = classification_loss + self.l2_reg * l2_reg_loss
            # results["loss"] = classification_loss

        return results
