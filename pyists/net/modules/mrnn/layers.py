"""

"""


import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class MrnnFcnRegression(nn.Module):
    """M-RNN fully connection regression Layer"""

    def __init__(self, feature_num):
        super().__init__()
        self.U = Parameter(torch.Tensor(feature_num, feature_num))
        self.V1 = Parameter(torch.Tensor(feature_num, feature_num))
        self.V2 = Parameter(torch.Tensor(feature_num, feature_num))
        self.beta = Parameter(torch.Tensor(feature_num))  # bias beta
        self.final_linear = nn.Linear(feature_num, feature_num)
        # Relation mask: exclude self-connections when feature_num>1; allow self when feature_num==1
        m = torch.ones(feature_num, feature_num) - torch.eye(feature_num, feature_num)
        if feature_num == 1:
            m = torch.ones(1, 1)
        self.register_buffer("m", m)
        self.reset_parameters()

    def reset_parameters(self):
        # Xavier uniform for weight matrices, zeros for bias
        nn.init.xavier_uniform_(self.U)
        nn.init.xavier_uniform_(self.V1)
        nn.init.xavier_uniform_(self.V2)
        nn.init.zeros_(self.beta)
        nn.init.xavier_uniform_(self.final_linear.weight)
        if self.final_linear.bias is not None:
            nn.init.zeros_(self.final_linear.bias)

    def forward(self, x, missing_mask, target):
        h_t = torch.sigmoid(
            F.linear(x, self.U * self.m)
            + F.linear(target, self.V1 * self.m)
            + F.linear(missing_mask, self.V2)
            + self.beta
        )
        x_hat_t = self.final_linear(h_t)  # remove sigmoid activation function
        return x_hat_t
