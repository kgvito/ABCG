"""

"""
import math

import torch
from torch import nn
import torch.nn.functional as F




class AttentionGuidedGate(nn.Module):
    def __init__(self, d_model, n_steps, dropout=0.1, activate='gelu'):
        super(AttentionGuidedGate, self).__init__()
        # 特征提取
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)

        # 门控计算
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU() if activate == 'gelu' else nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k):
        # q, k: [b, C, L]
        # transpose to [b, L, C] for processing
        q_t, k_t = q.permute(0, 2, 1), k.permute(0, 2, 1)

        # feature extraction
        q_feat = self.q_proj(q_t)  # [b, L, C]
        k_feat = self.k_proj(k_t)  # [b, L, C]

        # calculate attention scores
        attn = torch.bmm(q_feat, k_feat.transpose(1, 2)) / math.sqrt(q_feat.size(-1))  # [b, L, L]
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # weighted context
        context = torch.bmm(attn, k_feat)  # [b, L, C]

        # calculate gate weights
        gate_input = torch.cat([q_feat, context], dim=-1)  # [b, L, 2C]
        gate = self.gate_net(gate_input)  # [b, L, 1]

        # transpose back to original dimension
        gate = gate.permute(0, 2, 1)  # [b, 1, L]

        return gate


class DynamicConvGate(nn.Module):
    def __init__(self, d_model, n_steps, kernel_size=3, dropout=0.1, activate='gelu'):
        super(DynamicConvGate, self).__init__()
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2)
        self.norm = nn.BatchNorm1d(d_model)

        # dynamic weight generation
        self.weight_gen = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU() if activate == 'gelu' else nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k):
        # extract local features
        k_local = self.conv1d(k)  # [b, C, L]
        q_local = self.conv1d(q)  # [b, C, L]

        # apply BatchNorm1d
        k_local = self.norm(k_local)  # [b, C, L]
        q_local = self.norm(q_local)  # [b, C, L]

        # transpose to [b, L, C] for processing
        k_t = k_local.permute(0, 2, 1)  # [b, L, C]
        q_t = q_local.permute(0, 2, 1)  # [b, L, C]

        # calculate gate weights
        gate_input = torch.cat([q_t, k_t], dim=-1)  # [b, L, 2C]
        gate = self.weight_gen(gate_input)  # [b, L, 1]
        gate = gate.permute(0, 2, 1)  # [b, 1, L]

        return gate


class AdaptiveFeatureFusionGate(nn.Module):
    def __init__(self, d_model, n_steps, dropout=0.1, activate='gelu'):
        super(AdaptiveFeatureFusionGate, self).__init__()
        # feature transformation
        self.q_transform = nn.Linear(d_model, d_model)
        self.k_transform = nn.Linear(d_model, d_model)

        # channel attention
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(d_model, d_model // 4, 1),
            nn.ReLU() if activate == 'gelu' else nn.ReLU(),
            nn.Conv1d(d_model // 4, d_model, 1),
            nn.Sigmoid()
        )

        # spatial attention
        self.spatial_attn = nn.Sequential(
            nn.Conv1d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        # fusion gate
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU() if activate == 'gelu' else nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k):
        # feature transformation
        q_t = q.permute(0, 2, 1)  # [b, L, C]
        k_t = k.permute(0, 2, 1)  # [b, L, C]
        q_feat = self.q_transform(q_t).permute(0, 2, 1)  # [b, C, L]
        k_feat = self.k_transform(k_t).permute(0, 2, 1)  # [b, C, L]

        # channel attention
        q_channel = self.channel_attn(q_feat) * q_feat  # [b, C, L]
        k_channel = self.channel_attn(k_feat) * k_feat  # [b, C, L]

        # spatial attention
        q_avg = torch.mean(q_channel, dim=1, keepdim=True)  # [b, 1, L]
        q_max, _ = torch.max(q_channel, dim=1, keepdim=True)  # [b, 1, L]
        q_spatial = torch.cat([q_avg, q_max], dim=1)  # [b, 2, L]
        q_spatial = self.spatial_attn(q_spatial) * q_channel  # [b, C, L]

        k_avg = torch.mean(k_channel, dim=1, keepdim=True)
        k_max, _ = torch.max(k_channel, dim=1, keepdim=True)
        k_spatial = torch.cat([k_avg, k_max], dim=1)
        k_spatial = self.spatial_attn(k_spatial) * k_channel

        # fusion gate calculation
        q_final = q_spatial.permute(0, 2, 1)  # [b, L, C]
        k_final = k_spatial.permute(0, 2, 1)  # [b, L, C]
        gate_input = torch.cat([q_final, k_final], dim=-1)  # [b, L, 2C]
        gate = self.fusion_gate(gate_input)  # [b, L, 1]
        gate = gate.permute(0, 2, 1)  # [b, 1, L]

        return gate


class CNN2Former(nn.Module):
    def __init__(
            self,
            n_steps=512,
            d_model=512,
            n_heads=8,
            dropout=0.1,
            gate_type="adaptive",
            activate='gelu',
    ):
        super(CNN2Former, self).__init__()
        self.cnn2former = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)

        # select gate type
        if gate_type == "attention":
            self.gate = AttentionGuidedGate(d_model, n_steps, dropout, activate)
        elif gate_type == "conv":
            self.gate = DynamicConvGate(d_model, n_steps, dropout=dropout, activate=activate)
        elif gate_type == "adaptive":
            self.gate = AdaptiveFeatureFusionGate(d_model, n_steps, dropout, activate)
        else:
            raise ValueError(f"Unknown gate type: {gate_type}")

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # learnable temperature parameter
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)

        self.init_weights()

    def init_weights(self):
        if isinstance(self.cnn2former, nn.MultiheadAttention):
            nn.init.xavier_uniform_(self.cnn2former.in_proj_weight)
            nn.init.xavier_uniform_(self.cnn2former.out_proj.weight)
            nn.init.constant_(self.cnn2former.in_proj_bias, 0.)
            nn.init.constant_(self.cnn2former.out_proj.bias, 0.)
        if isinstance(self.norm1, nn.LayerNorm):
            nn.init.constant_(self.norm1.weight, 1.)
            nn.init.constant_(self.norm1.bias, 0.)
        if isinstance(self.norm2, nn.LayerNorm):
            nn.init.constant_(self.norm2.weight, 1.)
            nn.init.constant_(self.norm2.bias, 0.)

    def forward(self, q, k, v):
        # save original input for residual connection
        identity = v

        # calculate gate weights
        q_t, k_t, v_t = q.permute(0, 2, 1), k.permute(0, 2, 1), v.permute(0, 2, 1)
        gate_k = self.gate(q_t, k_t) / self.temperature
        gate_v = self.gate(q_t, v_t) / self.temperature

        # apply gate
        k_gated = gate_k * k_t + (1 - gate_k) * q_t
        v_gated = gate_v * v_t + (1 - gate_v) * q_t

        # transpose back to original dimension
        k_gated, v_gated = k_gated.permute(0, 2, 1), v_gated.permute(0, 2, 1)

        # apply attention

        v_gated = self.norm1(v_gated)
        x, attn = self.cnn2former(q, k_gated, v_gated)

        # residual connection and normalization
        x = self.norm2(x + identity)
        x = self.dropout(x)

        return x, attn


class Former2CNN(nn.Module):
    def __init__(
            self,
            n_steps=512,
            d_model=512,
            n_heads=8,
            dropout=0.1,
            gate_type="adaptive",
            activate='gelu',
    ):
        super(Former2CNN, self).__init__()
        self.former2cnn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads,
                                                dropout=dropout,
                                                batch_first=True)
        # select gate type
        if gate_type == "attention":
            self.gate = AttentionGuidedGate(d_model, n_steps, dropout, activate)
        elif gate_type == "conv":
            self.gate = DynamicConvGate(d_model, n_steps, dropout=dropout, activate=activate)
        elif gate_type == "adaptive":
            self.gate = AdaptiveFeatureFusionGate(d_model, n_steps, dropout, activate)
        else:
            raise ValueError(f"Unknown gate type: {gate_type}")

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # learnable temperature parameter
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)

        self.init_weights()

    def init_weights(self):
        if isinstance(self.former2cnn, nn.MultiheadAttention):
            nn.init.xavier_uniform_(self.former2cnn.in_proj_weight)
            nn.init.xavier_uniform_(self.former2cnn.out_proj.weight)
            nn.init.constant_(self.former2cnn.in_proj_bias, 0.)
            nn.init.constant_(self.former2cnn.out_proj.bias, 0.)
        if isinstance(self.norm1, nn.LayerNorm):
            nn.init.constant_(self.norm1.weight, 1.)
            nn.init.constant_(self.norm1.bias, 0.)
        if isinstance(self.norm2, nn.LayerNorm):
            nn.init.constant_(self.norm2.weight, 1.)
            nn.init.constant_(self.norm2.bias, 0.)

    def forward(self, q, k, v):
        # save original input for residual connection
        identity = v

        # calculate gate weights
        q_t, k_t, v_t = q.permute(0, 2, 1), k.permute(0, 2, 1), v.permute(0, 2, 1)
        gate_k = self.gate(q_t, k_t) / self.temperature
        gate_v = self.gate(q_t, v_t) / self.temperature

        # apply gate
        k_gated = gate_k * k_t + (1 - gate_k) * q_t
        v_gated = gate_v * v_t + (1 - gate_v) * q_t

        # transpose back to original dimension
        k_gated, v_gated = k_gated.permute(0, 2, 1), v_gated.permute(0, 2, 1)

        # apply attention
        v_gated = self.norm1(v_gated)
        x, attn = self.former2cnn(q, k_gated, v_gated)

        # residual connection and normalization
        x = self.norm2(x + identity)
        x = self.dropout(x)

        return x, attn