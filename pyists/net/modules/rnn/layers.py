"""

"""
import torch
from torch import nn



class RNNLayer(nn.Module):
    """
    RNN layer
    :param input_size: int, input size of the RNN layer
    :param hidden_size: int, hidden size of the RNN layer
    :param num_layers: int, number of layers of the RNN layer
    :param bias: bool, whether to use bias in the RNN layer
    :param batch_first: bool, whether to use batch first in the RNN layer
    :param dropout: float, dropout rate in the RNN layer
    :param bidirectional: bool, whether to use bidirectional in the RNN layer
    :param rnn_mode: str, type of RNN, LSTM or GRU

    Example:
        >>> rnn_layer = RNNLayer(input_size=10, hidden_size=20, num_layers=2, bias=True, batch_first=True, dropout=0.5, bidirectional=True, rnn_mode='LSTM')
        >>> x = torch.randn(3, 5, 10)
    """

    def __init__(self,
                 n_features: int,
                 d_hidden: int,
                 n_layers: int = 1,
                 bias: bool = True,
                 batch_first: bool = False,
                 dropout: float = 0.,
                 bidirectional: bool = False,
                 rnn_mode: str = 'LSTM'
                 ):
        super(RNNLayer, self).__init__()
        self.rnn = None
        self.n_features = n_features
        self.d_hidden = d_hidden
        self.n_layers = n_layers
        self.bias = bias
        self.batch_first = batch_first
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.rnn_mode = rnn_mode.lower()
        self.rnn_map()

    def rnn_map(self):
        assert isinstance(self.rnn_mode, str), 'rnn_mode must be a string'
        if self.rnn_mode.lower() == 'lstm':
            self.rnn = nn.LSTM(input_size=self.n_features,
                               hidden_size=self.d_hidden,
                               num_layers=self.n_layers,
                               bias=self.bias,
                               batch_first=self.batch_first,
                               dropout=self.dropout,
                               bidirectional=self.bidirectional)
        elif self.rnn_mode.lower() == 'gru':
            self.rnn = nn.GRU(input_size=self.n_features,
                              hidden_size=self.d_hidden,
                              num_layers=self.n_layers,
                              bias=self.bias,
                              batch_first=self.batch_first,
                              dropout=self.dropout,
                              bidirectional=self.bidirectional)
        elif self.rnn_mode.lower() == 'rnn':
            self.rnn = nn.RNN(input_size=self.n_features,
                              hidden_size=self.d_hidden,
                              num_layers=self.n_layers,
                              bias=self.bias,
                              batch_first=self.batch_first,
                              dropout=self.dropout,
                              bidirectional=self.bidirectional)
        else:
            raise ValueError(f'rnn_mode must be one of LSTM, GRU, RNN, lstm, gru or rnn, but got {self.rnn_mode}')

    def forward(self, x, h=None):
        """
        x.shape: (batch_size, seq_len, n_features)
        :param x:
        :param h:
        :return:
        """
        if not self.batch_first:
            x = x.transpose(0, 1)
        if h is None:
            h = self.init_hidden(x.size(0), x.device)

        out, h = self.rnn(x, h)

        if not self.batch_first:
            out = out.transpose(0, 1)
        return out, h

    def init_hidden(self, batch_size: int, device: str = 'cuda') -> torch.Tensor:
        if self.rnn_mode.lower() == 'lstm':
            h = (torch.zeros(self.n_layers * (1 + self.bidirectional), batch_size, self.d_hidden).to(device),
                 torch.zeros(self.n_layers * (1 + self.bidirectional), batch_size, self.d_hidden).to(device)
                 )
        elif self.rnn_mode.lower() == 'gru' or self.rnn_mode.lower() == 'rnn':
            h = torch.zeros(self.n_layers * (1 + self.bidirectional), batch_size, self.d_hidden).to(device)
        else:
            raise NotImplementedError
        return h
