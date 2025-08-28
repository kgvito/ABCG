"""MTAN Classification Encoder Module

This module implements the classification encoder for MTAN, which corresponds
to the enc_mtan_classif class in the original implementation.
"""

import torch
import torch.nn as nn
import numpy as np

from .attention import MultiTimeAttention


class MtanClassifEncoder(nn.Module):
    """MTAN Classification Encoder
    
    This class implements the classification encoder of MTAN, which directly
    performs classification without the encoder-decoder structure.
    It corresponds to the enc_mtan_classif class in the original implementation.
    
    Args:
        input_dim (int): Input feature dimension
        query (torch.Tensor): Query tensor for attention
        nhidden (int): Hidden dimension. Default: 16
        embed_time (int): Time embedding dimension. Default: 16
        num_heads (int): Number of attention heads. Default: 1
        learn_emb (bool): Whether to learn time embeddings. Default: True
        freq (float): Frequency parameter for time embedding. Default: 10.0
        n_classes (int): Number of output classes. Default: 2
        device (str): Device to run on. Default: 'cuda'
    """
    
    def __init__(
            self,
            input_dim: int,
            query: torch.Tensor,
            nhidden: int = 16,
            embed_time: int = 16,
            num_heads: int = 1,
            learn_emb: bool = True,
            freq: float = 10.0,
            n_classes: int = 2,
            device: str = 'cuda',
            dropout: float = 0.0
    ):
        super(MtanClassifEncoder, self).__init__()
        assert embed_time % num_heads == 0
        self.freq = freq
        self.embed_time = embed_time
        self.learn_emb = learn_emb
        self.dim = input_dim
        self.device = device
        self.nhidden = nhidden
        self.query = query
        self.att = MultiTimeAttention(2 * input_dim, nhidden, embed_time, num_heads, dropout)
        
        self.enc = nn.GRU(nhidden, nhidden, dropout=dropout)
        if learn_emb:
            self.periodic = nn.Linear(1, embed_time - 1)
            self.linear = nn.Linear(1, 1)
        
        # Ensure model is on the specified device
        self.to(device)
    
    def learn_time_embedding(self, tt):
        """Learn time embeddings"""
        tt = tt.to(self.device)
        tt = tt.unsqueeze(-1)
        out2 = torch.sin(self.periodic(tt))
        out1 = self.linear(tt)
        return torch.cat([out1, out2], -1)
    
    def time_embedding(self, pos, d_model):
        """Fixed time embeddings"""
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model)
        position = 48. * pos.unsqueeze(2)
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             -(np.log(self.freq) / d_model))
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe
    
    def forward(self, x, time_steps):
        """Forward pass
        
        Args:
            x (torch.Tensor): Input tensor with features and mask concatenated
            time_steps (torch.Tensor): Time steps tensor
            
        Returns:
            torch.Tensor: Classification logits
        """
        time_steps = time_steps.cpu()
        mask = x[:, :, self.dim:]
        mask = torch.cat((mask, mask), 2)
        if self.learn_emb:
            key = self.learn_time_embedding(time_steps).to(self.device)
            query = self.learn_time_embedding(self.query.unsqueeze(0)).to(self.device)
        else:
            key = self.time_embedding(time_steps, self.embed_time).to(self.device)
            query = self.time_embedding(self.query.unsqueeze(0), self.embed_time).to(self.device)
        
        out = self.att(query, key, x, mask)
        out = out.permute(1, 0, 2)
        _, out = self.enc(out)
        return out.squeeze(0)