"""

"""
import numpy as np
import torch
from torch import nn


class PositionalEncodingTF(nn.Module):
    def __init__(self, d_model, max_len=500, MAX=10000, device: str = 'cuda'):
        super(PositionalEncodingTF, self).__init__()
        self.max_len = max_len
        self.d_model = d_model
        self.MAX = MAX
        self._num_timescales = (d_model // 2) if d_model % 2 == 0 else ((d_model + 1) // 2)
        self.device = device

    def getPE(self, P_time):
        B = P_time.shape[1]
        timescales = self.max_len ** np.linspace(0, 1, self._num_timescales)
        times = torch.Tensor(P_time.cpu()).unsqueeze(2)
        scaled_time = times / torch.Tensor(timescales[None, None, :])
        pe = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=-1).to(torch.float32)  # T x B x d_model
        if self.d_model % 2 != 0:
            pe = pe[:, :, :-1]
        return pe

    def forward(self, P_time):
        pe = self.getPE(P_time)
        pe = pe.to(self.device)
        return pe
