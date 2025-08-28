
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------Embedding---------------------------------------------------------------------

class TokenEmbedding(nn.Module):
    def __init__(self, n_features, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=n_features, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):

        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class TimeEmbedding(nn.Module):
    def __init__(
            self,
            in_features,
            n_hidden,
            d_model,
            activate="gelu",
            time_activate="sin",
    ):
        super(TimeEmbedding, self).__init__()
        self.l1 = TimeActivation(in_features, d_model, time_activate)
        self.fc1 = nn.Linear(d_model, d_model)
        self.activation = nn.ReLU()
        
        # initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """initialize weights"""
        # initialize linear layer
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.constant_(self.fc1.bias, 0)
        
        # initialize TimeActivation layer
        if hasattr(self.l1, 'w'):
            nn.init.xavier_uniform_(self.l1.w)
        if hasattr(self.l1, 'b'):
            nn.init.constant_(self.l1.b, 0)
        if hasattr(self.l1, 'w0'):
            nn.init.xavier_uniform_(self.l1.w0)
        if hasattr(self.l1, 'b0'):
            nn.init.constant_(self.l1.b0, 0)

    def forward(self, x):
        """

        :param x: input data
        :return: output data
        """
        x = self.l1(x)
        x = self.activation(self.fc1(x))
        return x


def t2v(tau, f, w, b, w0, b0):
    """
    Transform time to vector.
    :param tau: time
    :param f: activation function
    :param w: weight
    :param b: bias
    :param w0: weight0
    :param b0: bias0
    :return: output data
    """
    scores = torch.matmul(tau, w) + b
    v1 = f(scores)
    v2 = torch.matmul(tau, w0) + b0
    v = torch.cat([v1, v2], -1)
    scores = F.softmax(v, dim=-1)
    scores = scores * v
    return scores


class TimeActivation(nn.Module):
    def __init__(
            self,
            in_features: int,
            out_features: int,
            time_activate: str = "sin",
    ):
        super(TimeActivation, self).__init__()
        self.out_features = out_features
        self.w0 = nn.parameter.Parameter(torch.randn(in_features, 1))
        self.b0 = nn.parameter.Parameter(torch.randn(1))
        self.w = nn.parameter.Parameter(torch.randn(in_features, out_features - 1))
        self.b = nn.parameter.Parameter(torch.randn(out_features - 1))

        if time_activate == "sin":
            self.f = torch.sin
        elif time_activate == "cos":
            self.f = torch.cos
        else:
            raise ValueError("Invalid time activation function")

    def forward(self, tau):
        """
        Transform time to vector.
        :param tau: time
        :return: output data
        """
        return t2v(tau, self.f, self.w, self.b, self.w0, self.b0)


class DataEmbedding(nn.Module):
    def __init__(
            self,
            n_features,
            d_model,
            dropout,
    ):
        super(DataEmbedding, self).__init__()
        self.value_embedding = TokenEmbedding(n_features=n_features, d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        """
        Transform data to vector.
        :param x: input data
        :return: output data
        """
        # x = self.value_embedding(x) + self.position_embedding(x)
        x = self.value_embedding(x)
        return self.dropout(x)
