

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiTimeAttention(nn.Module):

    def __init__(
            self,
            input_dim: int,
            nhidden: int = 16,
            embed_time: int = 16,
            num_heads: int = 1,
            dropout: float = 0.0
    ):
        super(MultiTimeAttention, self).__init__()
        assert embed_time % num_heads == 0
        self.embed_time = embed_time
        self.embed_time_k = embed_time // num_heads
        self.h = num_heads
        self.dim = input_dim
        self.nhidden = nhidden
        self.dropout = dropout
        self.linears = nn.ModuleList([nn.Linear(embed_time, embed_time),
                                      nn.Linear(embed_time, embed_time),
                                      nn.Linear(input_dim * num_heads, nhidden)])
        # Residual projection from value path and output normalization
        self.skip_proj = nn.Linear(input_dim, nhidden)
        self.out_norm = nn.LayerNorm(nhidden)

    def attention(self, query, key, value, mask=None):
        """Memory-efficient scaled dot-product attention.

        Equivalent to the official implementation but avoids expanding over
        the feature dimension, reducing memory and improving speed.
        """
        B, _, K, D = value.shape  # value: [B, 1, K, dim]
        d_k = query.size(-1)      # query: [B, h, Q, d_k]
        # Scores: [B, h, Q, K]
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        # Aggregate mask across feature dim to obtain a key-wise mask and avoid
        # creating a [B,h,Q,K,dim] tensor.
        if mask is not None:
            # mask input is [B,1,K,dim] here (forward() adds head dim earlier)
            if mask.dim() == 4:
                key_mask = (mask.sum(dim=-1) > 0).unsqueeze(1)  # [B,1,K]
            elif mask.dim() == 3:
                key_mask = (mask.sum(dim=-1) > 0).unsqueeze(1)  # [B,1,K]
            elif mask.dim() == 2:
                key_mask = mask.unsqueeze(1)  # [B,1,K]
            else:
                key_mask = None
            if key_mask is not None:
                scores = scores.masked_fill(key_mask.unsqueeze(1) == 0, -1e9)

        # Softmax over K
        p_attn = F.softmax(scores, dim=-1)
        if self.dropout > 0:
            p_attn = F.dropout(p_attn, self.dropout)

        # Expand value across heads to [B, h, K, dim]
        value = value.expand(B, p_attn.shape[1], K, D)
        # Weighted sum over K: [B,h,Q,dim]
        # Use batched matmul to avoid einsum dimensionality issues
        # p_attn: [B,h,Q,K], value: [B,h,K,D] -> [B,h,Q,D]
        x = torch.matmul(p_attn, value)
        return x, p_attn

    def forward(self, query, key, value, mask=None):
        """Multi-head temporal attention.

        Shapes:
            query: [B, T, embed_time]
            key:   [B, T, embed_time]
            value: [B, T, input_dim]
        Returns:
            Tensor of shape [B, T, nhidden]
        """
        B, T, Dv = value.size()
        # Project and split heads: [B, h, T, d_k]
        q = self.linears[0](query).view(B, T, self.h, self.embed_time_k).transpose(1, 2).contiguous()
        k = self.linears[1](key).view(B, T, self.h, self.embed_time_k).transpose(1, 2).contiguous()
        # Attention scores: [B, h, T, T]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.embed_time_k)
        if mask is not None:
            # mask can be [B,T,Dv] or [B,T]; reduce to key-wise mask [B,T]
            if mask.dim() == 3:
                key_mask = (mask.sum(dim=-1) > 0)
            elif mask.dim() == 2:
                key_mask = mask > 0
            else:
                key_mask = None
            if key_mask is not None:
                scores = scores.masked_fill(key_mask.unsqueeze(1).unsqueeze(1) == 0, -1e9)
        p_attn = F.softmax(scores, dim=-1)
        if self.dropout > 0:
            p_attn = F.dropout(p_attn, self.dropout)
        # Replicate value across heads: [B, h, T, Dv]
        v = value.unsqueeze(1).expand(B, self.h, T, Dv)
        # Weighted sum over time: [B, h, T, Dv]
        x = torch.matmul(p_attn, v)
        # Merge heads: [B, T, h*Dv] -> project to nhidden
        x = x.transpose(1, 2).contiguous().view(B, T, self.h * Dv)
        att_out = self.linears[-1](x)
        # Residual from value path
        skip = self.skip_proj(value)
        out = att_out + skip
        if self.dropout > 0:
            out = F.dropout(out, self.dropout)
        return self.out_norm(out).contiguous()
