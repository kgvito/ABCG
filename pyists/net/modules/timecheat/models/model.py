import math
import numpy as np
import torch
from torch import nn

from pyists.net.modules.timecheat.models.graph_layer import Encoder
from pyists.net.modules.timecheat.layers.Transformer_EncDec import (
    Encoder as FormerEncoder,
    EncoderLayer as FormerEncoderLayer,
)
from pyists.net.modules.timecheat.layers.SelfAttention_Family import (
    FullAttention,
    AttentionLayer,
)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        ).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class BackBone(nn.Module):
    def __init__(
        self,
        channels,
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
    ):
        super(BackBone, self).__init__()

        self.dim = channels
        self.ath = attn_head
        self.latent_dim = latent_dim
        self.n_layers = n_layers

        self.n_patches = n_patches
        self.register_buffer(
            "patch_range", torch.linspace(0, 1 * obs, self.n_patches + 1)
        )
        assert ref_points % self.n_patches == 0
        self.register_buffer("ref_points", torch.linspace(0, 1 * obs, ref_points))
        self.ref_points = self.ref_points.reshape(self.n_patches, -1)

        # graph patch
        self.encoder = Encoder(
            dim=self.dim,
            attn_head=self.ath,
            n_patches=self.n_patches,
            nkernel=self.latent_dim,
            n_layers=self.n_layers,
        )
        self.position_embedding = PositionalEmbedding(self.ref_points.size(-1))
        self.dropout = nn.Dropout(dropout)

        # transformer
        self.former = FormerEncoder(
            [
                FormerEncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            former_factor,
                            attention_dropout=dropout,
                            output_attention=former_output_attention,
                        ),
                        self.ref_points.size(-1),
                        former_heads,
                    ),
                    self.ref_points.size(-1),
                    former_dff,
                    dropout=dropout,
                    activation=former_activation,
                )
                for _ in range(former_layers)
            ],
            norm_layer=torch.nn.LayerNorm(self.ref_points.size(-1)),
        )

    def _split_patch(self, data, mask, time, i_patch):
        start, end, ref_points = (
            self.patch_range[i_patch],
            self.patch_range[i_patch + 1],
            self.ref_points[i_patch].to(data.device),
        )
        time_mask = torch.logical_and(
            torch.logical_and(time >= start, time <= end), mask.sum(-1) > 0
        )
        num_observed = time_mask.sum(1).long()

        n_ref_points = ref_points.size(0)
        patch = torch.zeros(
            data.size(0),
            num_observed.max() + n_ref_points,
            self.dim,
            device=data.device,
        )
        patch_mask, patch_time = torch.zeros_like(patch), torch.zeros(
            patch.size(0), patch.size(1), device=data.device
        )
        rp_mask, indices = torch.zeros_like(patch_mask), torch.arange(patch.size(1)).to(
            data.device
        )
        for i in range(data.size(0)):
            patch_mask[i, : num_observed[i], :] = mask[i, time_mask[i]]
            patch[i, : num_observed[i], :] = data[i, time_mask[i]]
            patch_time[i, : num_observed[i]] = time[i, time_mask[i]]

            # insert ref points
            patch_time[i, num_observed[i] : num_observed[i] + n_ref_points] = ref_points
            sorted_index = torch.cat(
                [
                    torch.argsort(patch_time[i, : num_observed[i] + n_ref_points]),
                    indices[num_observed[i] + n_ref_points :],
                ]
            )
            patch_mask[i] = patch_mask[i, sorted_index]
            patch[i] = patch[i, sorted_index]
            patch_time[i] = patch_time[i, sorted_index]
            rp_mask[
                i, sorted_index[num_observed[i] : num_observed[i] + n_ref_points]
            ] = 1.0
        # return patch.clone(), patch_mask.clone(), patch_time.clone(), rp_mask.clone()
        return patch, patch_mask, patch_time, rp_mask

    def embedding(self, vals, mask, time):

        # encoder
        repr_patch = []
        for i_patch in range(self.n_patches):
            v, m, t, rp_m = self._split_patch(vals, mask, time, i_patch)

            v = v * m
            context_mask = m + rp_m
            # out -> n_patch * B * {t_i} * channel * latent_dim
            repr, repr_mask, _, _ = self.encoder(t, v, context_mask, rp_m, i_patch)
            # repr_patch.append(repr[repr_mask.sum(-1) > 0, ...].reshape(repr.size(0), -1, self.dim).unsqueeze(1))
            repr_patch.append(
                repr[repr_mask == 1].reshape(repr.size(0), -1, self.dim).unsqueeze(1)
            )
        # combined, [batch x patch_num x patch_len x dim] => [batch x dim x patch_num x patch_len]
        repr_patch = torch.cat(repr_patch, dim=1).contiguous().permute(0, 3, 1, 2)

        # positional embedding
        repr_patch = torch.reshape(
            repr_patch,
            (
                repr_patch.shape[0] * repr_patch.shape[1],
                repr_patch.shape[2],
                repr_patch.shape[3],
            ),
        )
        repr_patch += self.position_embedding(repr_patch)
        repr_patch = self.dropout(repr_patch)

        # transformer encode
        embedding, _ = self.former(repr_patch)
        # [batch x dim x patch_num x patch_len] => [batch x dim x patch_len x patch_num]
        embedding = torch.reshape(
            embedding, (-1, self.dim, embedding.shape[-2], embedding.shape[-1])
        ).permute(0, 1, 3, 2)
        return embedding

    def forward(self, X, mask, time_steps):
        embedding = self.embedding(X, mask, time_steps)
        return embedding
