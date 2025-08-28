"""

"""


from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.init as init

from .layers import MrnnFcnRegression


class BackboneMRNN(nn.Module):
    def __init__(self, n_steps, n_features, rnn_hidden_size):
        super().__init__()

        self.n_steps = n_steps
        self.n_features = n_features
        self.rnn_hidden_size = rnn_hidden_size

        self.f_rnn = nn.GRU(3, self.rnn_hidden_size, batch_first=True)
        self.b_rnn = nn.GRU(3, self.rnn_hidden_size, batch_first=True)
        self.concated_hidden_project = nn.Linear(self.rnn_hidden_size * 2, self.rnn_hidden_size)
        self.feature_projection = nn.Linear(self.rnn_hidden_size, 1)  # project to single feature dimension
        self.fcn_regression = MrnnFcnRegression(n_features)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize GRU weights: input with Xavier, recurrent with Orthogonal, biases zero
        for gru in [self.f_rnn, self.b_rnn]:
            for name, param in gru.named_parameters():
                if "weight_ih" in name:
                    init.xavier_uniform_(param)
                elif "weight_hh" in name:
                    init.orthogonal_(param)
                elif "bias" in name:
                    init.constant_(param, 0.0)

        # Initialize linear projection
        init.xavier_uniform_(self.concated_hidden_project.weight)
        if self.concated_hidden_project.bias is not None:
            init.constant_(self.concated_hidden_project.bias, 0.0)

        # Initialize FCN regression
        self.fcn_regression.reset_parameters()

    def gene_hidden_states(self, inputs, feature_idx):
        X_f = inputs["forward"]["X"][:, :, feature_idx].unsqueeze(dim=2)
        M_f = inputs["forward"]["missing_mask"][:, :, feature_idx].unsqueeze(dim=2)
        D_f = inputs["forward"]["deltas"][:, :, feature_idx].unsqueeze(dim=2)
        X_b = inputs["backward"]["X"][:, :, feature_idx].unsqueeze(dim=2)
        M_b = inputs["backward"]["missing_mask"][:, :, feature_idx].unsqueeze(dim=2)
        D_b = inputs["backward"]["deltas"][:, :, feature_idx].unsqueeze(dim=2)
        device = X_f.device
        batch_size = X_f.size()[0]

        f_hidden_state_0 = torch.zeros((1, batch_size, self.rnn_hidden_size), device=device)
        b_hidden_state_0 = torch.zeros((1, batch_size, self.rnn_hidden_size), device=device)
        f_input = torch.cat([X_f, M_f, D_f], dim=2)
        b_input = torch.cat([X_b, M_b, D_b], dim=2)
        hidden_states_f, _ = self.f_rnn(f_input, f_hidden_state_0)
        hidden_states_b, _ = self.b_rnn(b_input, b_hidden_state_0)
        hidden_states_b = torch.flip(hidden_states_b, dims=[1])

        # two-stage projection: keep more information
        hidden_features = self.concated_hidden_project(torch.cat([hidden_states_f, hidden_states_b], dim=2))  # [batch, steps, hidden_size]
        feature_estimation = self.feature_projection(hidden_features)  # [batch, steps, 1]

        return feature_estimation, hidden_states_f, hidden_states_b

    def forward(self, inputs: dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        X = inputs["forward"]["X"]
        M = inputs["forward"]["missing_mask"]

        feature_collector = []
        for f in range(self.n_features):
            feat_estimation, hid_states_f, hid_states_b = self.gene_hidden_states(inputs, f)
            feature_collector.append(feat_estimation)

        RNN_estimation = torch.concat(feature_collector, dim=2)
        RNN_imputed_data = M * X + (1 - M) * RNN_estimation
        FCN_estimation = self.fcn_regression(X, M, RNN_imputed_data)
        return RNN_estimation, RNN_imputed_data, FCN_estimation
