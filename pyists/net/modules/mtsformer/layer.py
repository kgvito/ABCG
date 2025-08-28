"""

"""
import torch
from torch import nn
from .conv import TemporalConv
from .encoder import SensorEncoder


class MTSFormer_Layer(nn.Module):
    def __init__(self, d_inp=36, d_hid=128, n_head=1, device='cuda'):
        super().__init__()
        self.d_inp = d_inp
        self.d_hid = d_hid
        self.local_conv1d = TemporalConv(in_channels=self.d_inp, out_channels=d_hid, kernel_size=7, stride=1,
                                         padding='same', device=device)
        timetoken_enc = nn.TransformerEncoderLayer(d_hid, nhead=1, dropout=0.0, batch_first=True)
        self.timetoken_enc = nn.TransformerEncoder(timetoken_enc, num_layers=1)

        self.sensor_transformer = SensorEncoder(d_inp, d_hid, 1)
        self.selfatt = nn.MultiheadAttention(d_hid, num_heads=n_head, dropout=0.2)
        self.layer_norm_1 = nn.LayerNorm(normalized_shape=self.d_hid)
        self.feedward = nn.Sequential(nn.Linear(in_features=d_hid, out_features=d_hid * 3),
                                      nn.ReLU(),
                                      nn.Linear(in_features=d_hid * 3, out_features=d_hid))

        self.layer_norm_2 = nn.LayerNorm(normalized_shape=self.d_hid)

    def forward(self, conv_data, att_data, sensor_data):
        conv_data = conv_data.permute(0, 2, 1)
        conv_data = self.local_conv1d(conv_data)
        conv_data = conv_data.permute(0, 2, 1)

        att_data = self.timetoken_enc(att_data)
        sensor_data = self.sensor_transformer(sensor_data)

        all_data = torch.cat([conv_data, att_data, sensor_data], dim=1)
        conv_len = conv_data.shape[1]
        att_len = conv_data.shape[1]

        all_data_att, _ = self.selfatt(all_data, all_data, all_data)
        all_data = all_data + all_data_att
        all_data_1 = self.layer_norm_1(all_data)
        all_data_2 = self.feedward(all_data_1)
        all_data_2 = self.layer_norm_2(all_data_2 + all_data_1)

        conv_data = all_data_2[:, :conv_len, :]
        att_data = all_data_2[:, conv_len:conv_len + att_len, :]
        sensor_data = all_data_2[:, conv_len + att_len:, :]

        return conv_data, att_data, sensor_data
