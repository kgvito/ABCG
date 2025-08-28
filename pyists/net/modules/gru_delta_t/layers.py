"""

"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRUDeltaT(nn.Module):
    """
    Multi-layer GRU structure, supporting concatenation of time dimension (Δt) in the input.
    If predictTime = True, a "time prediction" branch is added after the output layer.
    """

    def __init__(
            self,
            n_features,
            d_embedding,
            n_hidden,
            dropout_rate=0.5,
            use_time=True,
            log_eps=1e-10,
            predict_time=False,
            L2_output=0.001,
            L2_time=0.001,
            tradeoff=1.0
    ):
        super(GRUDeltaT, self).__init__()
        self.embed = nn.Linear(n_features, d_embedding)
        self.emb_dropout = nn.Dropout(dropout_rate)

        self.use_time = use_time
        self.predict_time = predict_time
        self.log_eps = log_eps
        self.L2_output = L2_output
        self.L2_time = L2_time
        self.tradeoff = tradeoff

        # calculate input size (considering time features)
        input_size = d_embedding
        if use_time:
            input_size += 1  # increase time dimension

        # GRU layer
        self.gru_layers = nn.ModuleList()
        prev_dim = input_size
        for hidden_dim in n_hidden:
            self.gru_layers.append(nn.GRU(prev_dim, hidden_dim, batch_first=True))
            prev_dim = hidden_dim

        self.dropout_layers = nn.ModuleList([nn.Dropout(dropout_rate) for _ in range(len(n_hidden))])

    def forward(self, x, mask=None, t=None):
        # x: [batch_size, seq_len, features]
        # embedding
        embedded = self.embed(x)  # [batch_size, seq_len, d_embedding]

        # if using time information, concatenate time features
        if self.use_time and t is not None:
            t_reshaped = t.unsqueeze(2)  # [batch_size, seq_len, 1]
            hidden = torch.cat([embedded, t_reshaped], dim=2)
        else:
            hidden = embedded

        hidden = self.emb_dropout(hidden)

        # through multiple GRU layers
        for i, (gru, dropout) in enumerate(zip(self.gru_layers, self.dropout_layers)):
            hidden, _ = gru(hidden)
            hidden = dropout(hidden)
        return hidden

    def calc_loss(self, y_pred, y_true, mask, lengths, t_pred=None, t_true=None):
        # cross-entropy loss for medical code prediction
        code_loss = self.calc_code_loss(y_pred, y_true, mask, lengths)

        # L2 regularization
        l2_loss = self.L2_output * torch.sum(self.output_layer.weight ** 2)

        # if time prediction is needed, calculate the MSE loss for time prediction
        if self.predict_time and t_pred is not None and t_true is not None:
            time_loss = self.calc_time_loss(t_pred, t_true, mask, lengths)
            l2_loss += self.L2_time * torch.sum(self.time_layer.weight ** 2)
            return code_loss + self.tradeoff * time_loss + l2_loss

        return code_loss + l2_loss

    def calc_code_loss(self, y_pred, y_true, mask, lengths):
        """calculate the cross-entropy loss for medical code prediction"""
        y_pred = torch.clamp(y_pred, self.log_eps, 1.0 - self.log_eps)
        cross_entropy = -(y_true * torch.log(y_pred) + (1 - y_true) * torch.log(1 - y_pred))
        cross_entropy = cross_entropy.sum(dim=2)

        # apply mask and normalize by sequence length
        masked_loss = cross_entropy * mask
        loss_per_sample = masked_loss.sum(dim=0) / lengths
        return loss_per_sample.mean()

    @staticmethod
    def calc_time_loss(t_pred, t_true, mask, lengths):
        """calculate the MSE loss for time prediction"""
        squared_error = 0.5 * ((t_pred - t_true) ** 2)
        masked_error = squared_error * mask
        loss_per_sample = masked_error.sum(dim=0) / lengths
        return loss_per_sample.mean()
