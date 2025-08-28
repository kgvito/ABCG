import torch
from torch import nn
from torch.nn.utils import weight_norm
import torch.nn.functional as F

from pyists.net.modules.abcg.mamba.mamba import Mamba, MambaConfig


# global average pooling + 1*1 convolution + ReLU + 1*1 convolution + Sigmoid
class SE_Block(nn.Module):
    def __init__(self, inchannel, ratio=4):
        super(SE_Block, self).__init__()
        # global average pooling (Fsq operation)
        self.gap = nn.AdaptiveAvgPool1d(1)
        # two fully connected layers (Fex operation)
        self.fc = nn.Sequential(
            nn.Linear(inchannel, inchannel // ratio, bias=False),
            nn.GELU(),
            nn.Linear(inchannel // ratio, inchannel, bias=False),
            nn.Sigmoid()
        )
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        b, c, seq_len = x.size()
        # use torch.jit.script optimization
        y = self.gap(x)  # [b, c, 1]
        y = y.view(b, c)  # [b, c]
        y = self.fc(y)  # [b, c]
        y = y.view(b, c, 1)  # [b, c, 1]
        # use broadcast instead of expand_as to reduce memory usage
        return x * y


class SENet(nn.Module):
    expansion = 1

    def __init__(self, d_model, nhidden, kernel_size, activate='gelu', dropout=0.):
        super(SENet, self).__init__()
        self.conv1 = nn.Conv1d(d_model, nhidden, kernel_size=kernel_size, bias=False, padding='same')
        self.bn1 = nn.BatchNorm1d(nhidden)
        self.conv2 = nn.Conv1d(nhidden, d_model, kernel_size=kernel_size, bias=False, padding='same')
        self.bn2 = nn.BatchNorm1d(d_model)
        self.SE = SE_Block(d_model)
        self.activate = nn.GELU() if activate == 'gelu' else nn.ReLU()
        self.shortcut = nn.Sequential()

    def forward(self, x):
        x = self.activate(self.bn1(self.conv1(x)))  # torch.Size([50, 16, 256])
        x = self.activate(self.bn2(self.conv2(x)))
        SE_out = self.SE(x)
        x = x * SE_out
        x += self.shortcut(x)
        x = self.activate(x)
        return x


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        """
        crop module, crop the extra padding
        """
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        """
        equivalent to a residual block

        :param n_inputs: int, input channel number
        :param n_outputs: int, output channel number
        :param kernel_size: int, convolution kernel size
        :param stride: int, stride, usually 1
        :param dilation: int, dilation coefficient
        :param padding: int, padding coefficient
        :param dropout: float, dropout ratio
        """
        super(TemporalBlock, self).__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        # after conv1, the size of the output is actually (Batch, input_channel, seq_len + padding)
        self.chomp1 = Chomp1d(padding)  # crop the extra padding part, maintain the output time step as seq_len
        self.relu1 = nn.ReLU()

        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)  # crop the extra padding part, maintain the output time step as seq_len
        self.relu2 = nn.ReLU()

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1,
                                 self.conv2, self.chomp2, self.relu2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        """
        parameter initialization

        :return:
        """
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        """
        :param x: size of (Batch, input_channel, seq_len)
        :return:
        """
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCN(nn.Module):
    def __init__(self, num_inputs, channels, kernel_size=2, dropout=0.2, bidirectional=False):
        """
        :param num_inputs: int, input channel number
        :param channels: list, hidden channel number of each layer, e.g. [25,25,25,25] means there are 4 hidden layers, and the hidden channel number of each layer is 25
        :param kernel_size: int, convolution kernel size
        :param dropout: float, dropout ratio
        """
        super(TCN, self).__init__()
        self.bidirectional = bidirectional
        layers = []
        num_levels = len(channels)
        for i in range(num_levels):
            dilation_size = 2 ** i  # dilation coefficient: 1, 2, 4, 8...
            in_channels = num_inputs if i == 0 else channels[i - 1]  # determine the input channel number of each layer
            out_channels = channels[i]  # determine the output channel number of each layer
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size, dropout=dropout)]
        if self.bidirectional:
            self.network1 = nn.Sequential(*layers)

            self.network2 = nn.Sequential(*layers)
        else:
            self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        :param x: size of (Batch, input_channel, seq_len)
        :return: size of (Batch, output_channel, seq_len)
        """
        if self.bidirectional:
            x1 = self.network1(x)
            x2 = x.flip(1)
            x2 = self.network2(x2)
            x = torch.cat((x1, x2), dim=1)
        else:
            x = self.network(x)
        return x


class ChannelAttention(nn.Module):
    def __init__(self, d_out):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Conv1d(d_out, d_out // 2, 1, bias=True)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv1d(d_out // 2, d_out, 1, bias=True)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size):
        super(SpatialAttention, self).__init__()

        self.conv1 = nn.Conv1d(2, 1, kernel_size, padding='same', bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    def __init__(self, d_model, d_out, kernel_size, dilation,
                 stride: int = 1,
                 groups: int = 1,
                 bias: bool = True,
                 dropout=0.1,
                 activate: str = 'gelu'):
        super().__init__()
        # time domain convolution path
        self.conv = nn.Conv1d(d_model, d_out, kernel_size, stride=stride, groups=groups, bias=bias, dilation=dilation,
                              padding='same')
        self.norm1 = nn.BatchNorm1d(d_out)
        self.norm2 = nn.BatchNorm1d(d_out)
        self.activate = nn.GELU() if activate == 'gelu' else nn.ReLU()

        # attention mechanism
        self.ca = ChannelAttention(d_out)
        self.sa = SpatialAttention(kernel_size)

        # frequency domain path
        self.fft_conv = nn.Sequential(
            nn.Conv1d(2 * d_model, d_out, 1),
            nn.BatchNorm1d(d_out),
            nn.GELU() if activate == 'gelu' else nn.ReLU(),
            nn.Dropout(dropout)
        )  # input channel 2C (real part + imaginary part)

        # residual connection
        self.shortcut = nn.Sequential(
            nn.Conv1d(d_model, d_out, 1) if d_model != d_out else nn.Identity(),
            nn.BatchNorm1d(d_out)
        )

        self.dropout = nn.Dropout(dropout)

    def fft_transform(self, x):
        x_fft = torch.fft.rfft(x, dim=2)
        x_real = x_fft.real
        x_imag = x_fft.imag
        x_feat = torch.cat([x_real, x_imag], dim=1)  # (B, 2C, L//2+1)
        x_feat = F.interpolate(x_feat, size=x.shape[2])  # interpolate to align the time step length
        x_feat = self.fft_conv(x_feat)  # (B, d_out, L//2+1)
        return x_feat

    def forward(self, x):
        # time domain processing
        res = self.shortcut(x)
        x_conv = self.activate(self.norm1(self.conv(x)))
        x_att = self.ca(x_conv) * x_conv
        x_att = self.sa(x_att) * x_att

        # frequency domain processing
        x_freq = self.fft_transform(x)
        # x_freq = self.fft_norm(x_freq)

        # fusion
        out = x_att + x_freq + res  # time domain attention + frequency domain feature + residual
        out = self.norm2(out)
        out = self.activate(out)
        out = self.dropout(out)
        return out


class MultiScaleCBAM(nn.Module):
    def __init__(
            self,
            d_model,
            kernel_size,
            stride: int = 1,
            groups: int = 1,
            bias: bool = True,
            dropout: float = 0.1,
            activate: str = 'gelu'
    ):
        super(MultiScaleCBAM, self).__init__()
        kernel_list = [kernel_size // (2 ** i) for i in range(3)]  # [15 7 3]
        dilation_list = [2 ** i for i in range(3)]  # [1 2 4]
        d_out_list = [d_model // 2, d_model // 2, d_model - 2 * d_model // 3]
        self.weights = nn.Parameter(torch.ones(3))
        self.ms_cbam = nn.ModuleList(
            [CBAM(d_model, d_out_list[i], kernel_list[i], dilation_list[i], stride, groups, bias, dropout) for i in
             range(len(kernel_list))])
        # 1x1 convolution of cross-branch interaction
        self.cross_conv = nn.Conv1d(sum(d_out_list), d_model, kernel_size=1)
        # self.norm = nn.BatchNorm1d(d_model)
        self.activate = nn.GELU() if activate == 'gelu' else nn.ReLU()
        # self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        branch_outs = []
        res = x
        for i in range(len(self.ms_cbam)):
            out = self.ms_cbam[i](x)
            branch_outs.append(out)
        branch_outs = torch.cat(branch_outs, dim=1)

        # # dynamic weighted fusion
        weights = F.softmax(self.weights, dim=0)
        fused = sum(w * out for w, out in zip(weights, branch_outs))

        # cross-scale interaction
        fused = self.cross_conv(fused)
        out = fused + res

        # residual connection
        # out = self.norm(out)
        return self.activate(out)


class MeasurementEncoderLayer(nn.Module):
    expansion = 1

    def __init__(
            self,
            d_model,
            n_hidden,
            kernel_size,
            activate,
            stride,
            groups,
            bias,
            dropout,
            cnn_type="cbam_multi"
    ):
        super(MeasurementEncoderLayer, self).__init__()
        if cnn_type == 'senet':
            self.measurement_encoder = SENet(d_model, n_hidden, kernel_size, activate, dropout)
        elif cnn_type == 'tcn':
            self.measurement_encoder = TCN(d_model, [d_model, d_model], kernel_size, dropout)
        elif cnn_type == 'bitcn':
            hidden_size = int(d_model / 2)
            self.measurement_encoder = TCN(d_model, [hidden_size, hidden_size], kernel_size,
                                           dropout, bidirectional=True)
        elif cnn_type == 'cbam':
            self.measurement_encoder = CBAM(d_model, d_model, kernel_size, dilation=1, stride=stride, groups=groups,
                                            bias=bias,
                                            dropout=dropout,
                                            activate=activate)
        elif cnn_type == 'cbam_multi':
            self.measurement_encoder = MultiScaleCBAM(d_model, kernel_size, stride=stride, groups=groups, bias=bias,
                                                      dropout=dropout, activate=activate)
        else:
            assert False, 'Invalid cnn type'
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.measurement_encoder(x)
        x = x.permute(0, 2, 1)
        return x


class ConvModule(nn.Module):
    def __init__(self, n_inputs, n_outputs, activate='gelu', dropout=0.1):
        super(ConvModule, self).__init__()

        self.conv = nn.Conv1d(n_inputs, n_outputs, 3, bias=False, padding_mode='circular', padding=1)
        self.norm = nn.BatchNorm1d(n_outputs)
        self.activate = nn.GELU() if activate == 'gelu' else nn.ReLU()
        # self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.activate(x)
        # x = self.dropout(x)
        return x


    def init_weights(self):
        nn.init.kaiming_uniform_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 0)
