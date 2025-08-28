"""

"""
import torch
import torch.nn as nn
import numpy as np

from .attention import MultiTimeAttention


class MtanRNNEncoder(nn.Module):
    def __init__(
            self,
            n_features: int,
            query: torch.Tensor,
            latent_dim: int = 2,
            d_hidden: int = 16,
            embed_time: int = 16,
            n_heads: int = 1,
            learn_emb: bool = False,
            device: str = 'cuda',
    ):
        super(MtanRNNEncoder, self).__init__()
        self.embed_time = embed_time
        self.n_features = n_features
        self.device = device
        self.d_hidden = d_hidden
        self.query = query
        self.learn_emb = learn_emb
        self.att = MultiTimeAttention(2 * n_features, d_hidden, embed_time, n_heads)
        self.gru_rnn = nn.GRU(d_hidden, d_hidden, bidirectional=True, batch_first=True)
        self.hiddens_to_z0 = nn.Sequential(
            nn.Linear(2 * d_hidden, 50),
            nn.ReLU(),
            nn.Linear(50, latent_dim * 2))
        if learn_emb:
            self.periodic = nn.Linear(1, embed_time - 1)
            self.linear = nn.Linear(1, 1)
        
        # ensure model is on the specified device
        self.to(device)

    def learn_time_embedding(self, tt):
        tt = tt.to(self.device)
        tt = tt.unsqueeze(-1)
        out2 = torch.sin(self.periodic(tt))
        out1 = self.linear(tt)
        return torch.cat([out1, out2], -1)

    def fixed_time_embedding(self, pos):
        d_model = self.embed_time
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model, device=pos.device)
        position = 48. * pos.unsqueeze(2)
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             -(np.log(10.0) / d_model))
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x, time_steps):
        time_steps = time_steps.cpu()
        mask = x[:, :, self.n_features:]
        mask = torch.cat((mask, mask), 2)
        if self.learn_emb:
            key = self.learn_time_embedding(time_steps).to(self.device)  # [B,T,d]
            q_single = self.learn_time_embedding(self.query.unsqueeze(0)).to(self.device)  # [1,T,d]
        else:
            key = self.fixed_time_embedding(time_steps).to(self.device)
            q_single = self.fixed_time_embedding(self.query.unsqueeze(0)).to(self.device)
        # expand query to batch size to avoid implicit broadcasting on matmul
        query = q_single.expand(key.size(0), -1, -1).contiguous()  # [B,T,d]
        out = self.att(query, key, x, mask)
        out = out.contiguous().float()
        # Ensure cuDNN fused kernels see contiguous params
        self.gru_rnn.flatten_parameters()
        out, _ = self.gru_rnn(out)
        out = torch.tanh(out)
        out = self.hiddens_to_z0(out)  # [batch_size,embed_time, d_model * 2]
        return out
