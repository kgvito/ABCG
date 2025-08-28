import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.parameter import Parameter

class GRUDCell(nn.Module):
    def __init__(self, input_size, hidden_size, dropout):
        super(GRUDCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.dropout = dropout

        self.W_gamma = nn.Parameter(torch.zeros(1,input_size), requires_grad=True)
        self.b_gamma = nn.Parameter(torch.zeros(1,input_size), requires_grad=True)
        self.W_gamma_h = nn.Parameter(torch.zeros(input_size, hidden_size), requires_grad=True)
        self.b_gamma_h = nn.Parameter(torch.zeros(1,hidden_size), requires_grad=True)

        self.W_z = nn.Parameter(torch.empty((input_size, hidden_size)), requires_grad=True)
        self.W_r = nn.Parameter(torch.empty((input_size, hidden_size)), requires_grad=True)
        self.W = nn.Parameter(torch.empty((input_size, hidden_size)), requires_grad=True)
        self.U_z = nn.Parameter(torch.empty((hidden_size, hidden_size)), requires_grad=True)
        self.U_r = nn.Parameter(torch.empty((hidden_size, hidden_size)), requires_grad=True)
        self.U = nn.Parameter(torch.empty((hidden_size, hidden_size)), requires_grad=True)
        self.V_z = nn.Parameter(torch.empty((input_size, hidden_size)), requires_grad=True)
        self.V_r = nn.Parameter(torch.empty((input_size, hidden_size)), requires_grad=True)
        self.V = nn.Parameter(torch.empty((input_size, hidden_size)), requires_grad=True)
        self.b_z = nn.Parameter(torch.zeros(1,hidden_size), requires_grad=True)
        self.b_r = nn.Parameter(torch.zeros(1,hidden_size), requires_grad=True)
        self.b = nn.Parameter(torch.zeros(1,hidden_size), requires_grad=True)

        nn.init.xavier_uniform_(self.W_z)
        nn.init.xavier_uniform_(self.W_r)
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.V_z)
        nn.init.xavier_uniform_(self.V_r)
        nn.init.xavier_uniform_(self.V)
        nn.init.orthogonal_(self.U_z)
        nn.init.orthogonal_(self.U_r)
        nn.init.orthogonal_(self.U)

        self.reset_dropout_masks()

    def reset_dropout_masks(self):
        self._dropout_mask = [torch.tensor(0),torch.tensor(0),torch.tensor(0)]
        self._recurrent_dropout_mask = [torch.tensor(0),torch.tensor(0),torch.tensor(0)]
        self._masking_dropout_mask = [torch.tensor(0),torch.tensor(0),torch.tensor(0)]

    def forward(self, input, state):
        # type: (Tuple[Tensor, Tensor, Tensor], Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tuple[Tensor, Tensor]]
        x_t, m_t, delta_t = input # (bsz,V) (bsz,V) (bsz)
        h_tm1, xprev = state # (bsz,V) (bsz,V) (bsz,d)
        xprev = xprev*(1-m_t) + m_t*x_t

        # create dropout masks
        if self.dropout>0 and self._dropout_mask[0].ndim==0:
            self._dropout_mask = [F.dropout(torch.ones_like(x_t), 
                                  self.dropout, self.training) for i in range(3)]
            self._recurrent_dropout_mask = [F.dropout(torch.ones_like(h_tm1),
                                             self.dropout, self.training) for i in range(3)]
            self._masking_dropout_mask  = [F.dropout(torch.ones_like(m_t), 
                                            self.dropout, self.training) for i in range(3)]
            
        gamma_t = torch.exp(-torch.clip(self.W_gamma*delta_t+self.b_gamma,min=0))
        x_t = m_t*x_t + (1-m_t)*gamma_t*xprev
        gamma_ht = torch.exp(-torch.clip(torch.matmul(delta_t,self.W_gamma_h)+self.b_gamma_h,min=0))
        h_tm1 = gamma_ht*h_tm1

        # apply 3 dropout masks to x_t, m_t, h_tm1
        if self.dropout>0:
            x_t_z = self._dropout_mask[0]*x_t
            x_t_r = self._dropout_mask[1]*x_t
            x_t_h = self._dropout_mask[2]*x_t
            m_t_z = self._masking_dropout_mask[0]*m_t
            m_t_r = self._masking_dropout_mask[1]*m_t
            m_t_h = self._masking_dropout_mask[2]*m_t
            h_tm1_z = self._recurrent_dropout_mask[0]*h_tm1
            h_tm1_r = self._recurrent_dropout_mask[1]*h_tm1
            h_tm1_h = self._recurrent_dropout_mask[2]*h_tm1
        else:
            x_t_z = x_t_r = x_t_h = x_t
            m_t_z = m_t_r = m_t_h = m_t
            h_tm1_z = h_tm1_r = h_tm1_h = h_tm1

        z_t = torch.sigmoid(torch.matmul(x_t_z, self.W_z)
                            +torch.matmul(h_tm1_z, self.U_z)
                            +torch.matmul(m_t_z,self.V_z)+self.b_z)
        r_t = torch.sigmoid(torch.matmul(x_t_r, self.W_r)
                            +torch.matmul(h_tm1_r, self.U_r)
                            +torch.matmul(m_t_r,self.V_r)+self.b_r)
        h_t = torch.tanh(torch.matmul(x_t_h,self.W)
                         +torch.matmul(r_t*h_tm1_h, self.U)
                         +torch.matmul(m_t_h,self.V)+self.b)
        h_t = (1-z_t)*h_tm1 + z_t*h_t

        return h_t, (h_t, xprev)
    
class TemporalDecay(nn.Module):
    """The module used to generate the temporal decay factor gamma in the GRU-D model.
    Please refer to the original paper :cite:`che2018GRUD` for more details.

    Attributes
    ----------
    W: tensor,
        The weights (parameters) of the module.
    b: tensor,
        The bias of the module.

    Parameters
    ----------
    input_size : int,
        the feature dimension of the input

    output_size : int,
        the feature dimension of the output

    diag : bool,
        whether to product the weight with an identity matrix before forward processing

    References
    ----------
    .. [1] `Che, Zhengping, Sanjay Purushotham, Kyunghyun Cho, David Sontag, and Yan Liu.
        "Recurrent neural networks for multivariate time series with missing values."
        Scientific reports 8, no. 1 (2018): 6085.
        <https://www.nature.com/articles/s41598-018-24271-9.pdf>`_

    """

    def __init__(self, input_size: int, output_size: int, diag: bool = False):
        super().__init__()
        self.diag = diag
        self.W = Parameter(torch.Tensor(output_size, input_size))
        self.b = Parameter(torch.Tensor(output_size))

        if self.diag:
            assert input_size == output_size
            m = torch.eye(input_size, input_size)
            self.register_buffer("m", m)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        std_dev = 1.0 / math.sqrt(self.W.size(0))
        self.W.data.uniform_(-std_dev, std_dev)
        if self.b is not None:
            self.b.data.uniform_(-std_dev, std_dev)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        """Forward processing of this NN module.

        Parameters
        ----------
        delta : tensor, shape [n_samples, n_steps, n_features]
            The time gaps.

        Returns
        -------
        gamma : tensor, of the same shape with parameter `delta`, values in (0,1]
            The temporal decay factor.
        """
        if self.diag:
            gamma = F.relu(F.linear(delta, self.W * Variable(self.m), self.b))
        else:
            gamma = F.relu(F.linear(delta, self.W, self.b))
        gamma = torch.exp(-gamma)
        return gamma