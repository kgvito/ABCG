"""

"""
import torch
from torch import nn




class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, n_layer=3, kernel_size=3, stride=1, padding='same', device='cuda'):
        super().__init__()
        self.n_layer = n_layer
        head_conv = [
            nn.Conv1d(in_channels, out_channels, padding=padding, kernel_size=kernel_size, dilation=1,
                      stride=stride).to(device)]
        self.conv_list = head_conv + [nn.Conv1d(out_channels,
                                                out_channels,
                                                padding=padding,
                                                kernel_size=kernel_size + i * 2,
                                                dilation=i + 1,
                                                stride=stride).to(device) for i in range(1, n_layer)]

    def forward(self, x):
        out = x
        for i in range(self.n_layer):
            out = self.conv_list[i](out)
            out_tanh = torch.tanh(out)
            out_sigmoid = torch.sigmoid(out)
            out_gate = out_tanh * out_sigmoid
            out = out + out_gate

        return out
