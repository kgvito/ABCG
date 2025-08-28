import torch
import torch.nn as nn
import torch.nn.functional as F


# (The implementation of SingleChannelInterp and CrossChannelInterp has been converted, see above)

class SingleChannelInterp(nn.Module):
    """
    PyTorch version of single_channel_interp layer
    Input x: Tensor, shape = (B, features, T)
      where features = 4*d_dim,
        - x[:, :d_dim, :]             => x_t, original signal, shape (B, d_dim, T)
        - x[:, d_dim:2*d_dim, :]        => m, mask or weight (used when not reconstruction), shape (B, d_dim, T)
        - x[:, 2*d_dim:3*d_dim, :]      => d, used to build reference information, shape (B, d_dim, T)
        - x[:, 3*d_dim:, :]             => m (used when reconstruction), shape (B, d_dim, T)
    Parameters:
      ref_points: number of reference time points for non-reconstruction mode
      hours_look_ahead: time span (hours), reference time points are uniformly distributed in [0, hours_look_ahead] in non-reconstruction mode
    """


    def __init__(self, n_features, n_steps, ref_points, hours_look_ahead):
        super(SingleChannelInterp, self).__init__()
        self.d_dim = n_features  # number of channels for each sub-module
        self.T = n_steps  # number of time steps
        self.ref_points = ref_points
        self.hours_look_ahead = hours_look_ahead  # unit: hour
        self.kernel = nn.Parameter(torch.zeros(self.d_dim), requires_grad=True)

    def forward(self, x, reconstruction=False):
        """
        Args:
          x: Tensor, shape = (B, 4*d_dim, T)
          reconstruction: bool, if True, run in reconstruction mode
        Returns:
          When reconstruction==True:
              Output shape = (B, 2*d_dim, T)
          Otherwise:
              Output shape = (B, 3*d_dim, ref_points)
        """

        B, F, T = x.shape
        # x_t: original signal, shape (B, d_dim, T)
        x_t = x[:, :self.d_dim, :]
        # d: used for reference distance calculation, shape (B, d_dim, T)
        d = x[:, 2 * self.d_dim:3 * self.d_dim, :]

        if reconstruction:
            # reconstruction mode: output time step is the same as the input time step
            output_dim = T
            # use the last group of channels as m, shape (B, d_dim, T)
            m = x[:, 3 * self.d_dim:, :]
            # construct reference tensor: expand d and tile itself, shape (B, d_dim, T, T)
            ref_t = d.unsqueeze(2).expand(-1, -1, output_dim, -1)  # (B, d_dim, T, T)
        else:
            # non-reconstruction mode
            output_dim = self.ref_points
            m = x[:, self.d_dim:2 * self.d_dim, :]  # (B, d_dim, T)
            # construct reference time, uniformly distributed in [0, hours_look_ahead], shape (1, 1, 1, ref_points)
            ref_t = torch.linspace(0, self.hours_look_ahead, self.ref_points, device=x.device)
            ref_t = ref_t.view(1, 1, 1, self.ref_points)

            # expand dimension, for broadcasting with ref_t
        # d: (B, d_dim, T) -> (B, d_dim, T, 1)
        d_exp = d.unsqueeze(-1)
        # m: (B, d_dim, T) -> (B, d_dim, T, 1)
        m_exp = m.unsqueeze(-1)
        # x_t: (B, d_dim, T) -> (B, d_dim, T, 1)
        x_t_exp = x_t.unsqueeze(-1)

        # calculate square difference norm = (d - ref_t)^2, shape according to mode
        norm = (d_exp - ref_t) ** 2  # (B, d_dim, T, output_dim)

        # construct constant tensor a, shape (1, d_dim, T, output_dim)
        a = torch.ones(1, self.d_dim, T, output_dim, device=x.device)
        # pos_kernel = log(1+exp(kernel)), shape (d_dim,) -> reshape to (1, d_dim, 1, 1)
        pos_kernel = torch.log1p(torch.exp(self.kernel)).view(1, self.d_dim, 1, 1).to(x.device)
        # calculate alpha, shape (1, d_dim, T, output_dim)
        alpha = a * pos_kernel

          # calculate weighted term: -alpha*norm + log(m_exp), shape (B, d_dim, T, output_dim)
        weighted_term = -alpha * norm + torch.log(m_exp + 1e-9)
        # on the time axis (dim=2) through logsumexp to get w, shape (B, d_dim, output_dim)
        w = torch.logsumexp(weighted_term, dim=2)
        # expand w to (B, d_dim, T, output_dim) for normalization
        w_tile = w.unsqueeze(2).expand(-1, -1, T, -1)
        # calculate w1, shape (B, d_dim, T, output_dim)
        w1 = torch.exp(-alpha * norm + torch.log(m_exp + 1e-9) - w_tile)
        # sum over time axis to get interpolated result y, shape (B, d_dim, output_dim)
        y = torch.sum(w1 * x_t_exp, dim=2)

        if reconstruction:
            # reconstruction mode: concatenate y and w in channel dimension
            rep1 = torch.cat([y, w], dim=1)  # (B, 2*d_dim, T)
        else:
            # non-reconstruction mode, calculate another set of interpolated y_trans (using kappa=10)
            w_t = torch.logsumexp(-10.0 * alpha * norm + torch.log(m_exp + 1e-9), dim=2)  # (B, d_dim, output_dim)
            w_t_tile = w_t.unsqueeze(2).expand(-1, -1, T, -1)
            w_t = torch.exp(-10.0 * alpha * norm + torch.log(m_exp + 1e-9) - w_t_tile)  # (B, d_dim, T, output_dim)
            # y_trans: shape (B, d_dim, output_dim)
            y_trans = torch.sum(w_t * x_t_exp, dim=2)
            # concatenate y, w and y_trans in channel dimension -> (B, 3*d_dim, ref_points)
            rep1 = torch.cat([y, w, y_trans], dim=1)
        return rep1


class CrossChannelInterp(nn.Module):
    """
    PyTorch version of cross_channel_interp layer
    Input x: Tensor, shape = (B, features, T)
      where features = 3*d_dim,
         - y = x[:, :d_dim, :]         -> (B, d_dim, T)
         - w = x[:, d_dim:2*d_dim, :]     -> (B, d_dim, T)
         - y_trans = x[:, 2*d_dim:3*d_dim, :]  -> (B, d_dim, T) (used when reconstruction=False)
    Parameters:
      cross_channel_interp: learnable matrix, shape=(d_dim, d_dim), initialized as identity matrix
    """

    def __init__(
            self,
            n_features,
            n_steps,
    ):
        super(CrossChannelInterp, self).__init__()
        self.d_dim = n_features  # number of input channels
        self.T = n_steps  # number of time steps
        self.cross_channel_interp = nn.Parameter(torch.eye(n_features), requires_grad=True)

    def build_params(self, input_shape):
        self.d_dim = input_shape[1] // 3
        self.T = input_shape[2]
        # define learnable parameters, initialized as identity matrix, shape: (d_dim, d_dim)
        self.cross_channel_interp = nn.Parameter(torch.eye(self.d_dim), requires_grad=True)

    def forward(self, x, reconstruction=False):
        """
        Args:
           x: Tensor, shape = (B, 3*d_dim, T)
                the first 2*d_dim channels are y and w, the third part (used when reconstruction==False) is y_trans
           reconstruction: bool, mode identifier
        Returns:
            If reconstruction==True:
              输出 shape = (B, d_dim, T)
           否则:
              Output shape = (B, 3*d_dim, T), concatenated with rep1, intensity, y_trans,
              where rep1: (B, d_dim, T), intensity: (B, d_dim, T), y_trans: (B, d_dim, T)
        """
        if not hasattr(self, 'd_dim'):
            self.build_params(x.shape)
        B, F, T = x.shape

        # y: (B, d_dim, T)
        y = x[:, :self.d_dim, :]
        # w: (B, d_dim, T)
        w = x[:, self.d_dim:2 * self.d_dim, :]
        # intensity: (B, d_dim, T)
        intensity = torch.exp(w)

        # transpose y and w: (B, T, d_dim)
        y_t = y.transpose(1, 2)
        w_t = w.transpose(1, 2)
        # save w2, for subsequent normalization, shape (B, T, d_dim)
        w2 = w_t.clone()

        # expand w_t: (B, T, d_dim, 1) -> tile to (B, T, d_dim, d_dim)
        w_exp = w_t.unsqueeze(-1).expand(B, T, self.d_dim, self.d_dim)
        # logsumexp along third dimension to get normalization factor den, shape (B, T, d_dim)
        den = torch.logsumexp(w_exp, dim=2)
        # normalize weights: (B, T, d_dim)
        w_norm = torch.exp(w2 - den)

        # calculate mean of y_t along time axis: (B, d_dim)
        mean = torch.mean(y_t, dim=1)
        # expand mean to (B, T, d_dim)
        mean_exp = mean.unsqueeze(1).expand(-1, T, -1)
        # use normalized weights to weight y_t minus mean, then multiply by learnable matrix, finally add mean
        # (w_norm * (y_t - mean_exp)): (B, T, d_dim)
        # then multiply by (d_dim, d_dim) matrix: (B, T, d_dim)
        w2_new = torch.matmul(w_norm * (y_t - mean_exp), self.cross_channel_interp.to(x.device)) + mean_exp
        # transpose back to (B, d_dim, T)
        rep1 = w2_new.transpose(1, 2)

        if not reconstruction:
            # if not reconstruction mode, need to process y_trans part
            y_trans = x[:, 2 * self.d_dim:3 * self.d_dim, :]  # (B, d_dim, T)
            # calculate residual part: y_trans - rep1
            y_trans = y_trans - rep1  # (B, d_dim, T)
            # concatenate rep1, intensity, y_trans, in channel dimension to form (B, 3*d_dim, T)
            rep1 = torch.cat([rep1, intensity, y_trans], dim=1)
        return rep1

    #########################################################################


# The following is the network model (PyTorch version of interp_net) built based on the above single-channel and cross-channel interpolation layers
#########################################################################

class InterpNet(nn.Module):
    """
    Model structure description:
      Input: Tensor, shape = (B, 4*num_features, timestamp)
        where num_features is d_dim in single_channel_interp
      Network flow:
        1. First, through SingleChannelInterp layer (sci) to perform single-channel interpolation, get different representations in two modes:
           - non-reconstruction mode: output shape = (B, 3*d_dim, ref_points)
           - reconstruction mode: output shape = (B, 2*d_dim, timestamp)
        2. Then, through CrossChannelInterp layer (cci) to perform cross-channel interpolation transformation:
           - non-reconstruction mode: output shape = (B, 3*d_dim, ref_points)
           - reconstruction mode: output shape = (B, d_dim, timestamp)
        3. Take the output interp of non-reconstruction mode, swap channel dimension and time dimension: from (B, 3*d_dim, ref_points) to (B, ref_points, 3*d_dim)
        4. Process the sequence through GRU layer (default returns the last state of the sequence, as representation)
        5. Finally, connect a fully connected layer, then output the main task prediction after Sigmoid activation
        6. At the same time, the output of the reconstruction mode is used as auxiliary output (aux_output)
    Parameters:
      num_features: corresponds to d_dim in single-channel interpolation, satisfying input channel number = 4*num_features
      timestamp: input time steps
      ref_points: number of reference interpolation points in non-reconstruction mode
      hours_look_ahead: number of hours at the end of the reference time axis in non-reconstruction mode
      hid: hidden state dimension of GRU
    """

    def __init__(
            self,
            n_features,
            n_steps,
            ref_points,
            hours_look_ahead,
            hid,
    ):
        super(InterpNet, self).__init__()
        self.num_features = n_features
        self.timestamp = n_steps
        self.ref_points = ref_points
        self.hours_look_ahead = hours_look_ahead
        self.hid = hid
        # single-channel interpolation layer, input channel number is 4*num_features
        self.sci = SingleChannelInterp(n_features=n_features, n_steps=n_steps, ref_points=ref_points,
                                       hours_look_ahead=hours_look_ahead)
        # cross-channel interpolation layer, input channel number is 3*num_features (non-reconstruction mode) or other (reconstruction mode)
        self.cci = CrossChannelInterp(n_features, n_steps)
        # GRU 层：输入 size = 3*num_features ，序列长度 = ref_points；batch_first=True 则输入 shape (B, seq_len, feature)
        self.gru = nn.GRU(input_size=3 * n_features, hidden_size=hid, batch_first=True, dropout=0.2)


    def forward(self, x):
        """
        Args:
          x: Tensor, shape = (B, 4*num_features, timestamp)
        Returns:
          main_output: Tensor, shape = (B, hid), the last hidden state of GRU
          aux_output: auxiliary output, from reconstruction branch
                      shape = (B, num_features, timestamp), used for reconstruction loss
        """
        # non-reconstruction branch: first through single channel interpolation (reconstruction=False), then through cross-channel interpolation (reconstruction=False)
        # sci(x, reconstruction=False) output: (B, 3*num_features, ref_points)
        interp = self.cci(self.sci(x, reconstruction=False), reconstruction=False)
        # reconstruction branch: sci(x, reconstruction=True) output (B, 2*num_features, timestamp)
        reconst = self.cci(self.sci(x, reconstruction=True), reconstruction=True)
        # auxiliary output is the result of this branch
        aux_output = reconst
        # swap dimensions of interp, from (B, 3*num_features, ref_points) to (B, ref_points, 3*num_features)
        z = interp.transpose(1, 2)
        # GRU processing, note that GRU returns (output, h_n)
        # output: (B, seq_len, hid), h_n: (num_layers, B, hid)
        _, h_n = self.gru(z)
        # take the last hidden state as representation: (B, hid)
        h_last = h_n[-1]
        # return GRU hidden state and auxiliary output
        return h_last, aux_output
