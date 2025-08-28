"""

"""
from torch import nn


class SensorEncoder(nn.Module):
    def __init__(self, d_inp=36, d_hid=128, n_head=1):
        super().__init__()
        transformer_layer = nn.TransformerEncoderLayer(d_model=d_hid, nhead=n_head, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(transformer_layer, num_layers=2)
        self.linear = nn.Linear(d_hid, d_hid)

    def forward(self, sensor_data):
        sensor_data = self.transformer_encoder(sensor_data)
        sensor_data = self.linear(sensor_data)
        return sensor_data
