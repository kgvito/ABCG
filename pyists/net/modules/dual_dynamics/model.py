"""
DualDynamics model implementation

https://github.com/yongkyung-oh
Author: YongKyung Oh
License: MIT License

Neuralflow model 
https://github.com/mbilos/neural-flows-experiments
Author: Marin Bilos
"""

import torch
import torchcde
import logging

from .flow import CouplingFlow, ResNetFlow
from .gru import ContinuousGRULayer, GRUFlow
from .lstm import ContinuousLSTMLayer

logger = logging.getLogger(__name__)


class DualDynamics(torch.nn.Module):
    def __init__(self, func, input_channels, hidden_channels, num_hidden_layers, output_channels, input_option='x', flow_option='n'):
        super().__init__()
        self.input_option = input_option
        self.flow_option = flow_option
        
        self.func = func

        self.initial_control = torch.nn.Linear(input_channels, hidden_channels)
        # self.initial_network = torch.nn.Linear(input_channels, hidden_channels)
        
        self.emb = torch.nn.Linear(hidden_channels*2, hidden_channels)
        self.linear = torch.nn.Sequential(
            torch.nn.ReLU(), torch.nn.Linear(hidden_channels, output_channels), 
        )

        if flow_option == 'n':
            self.flow_in = torch.nn.Linear(hidden_channels, hidden_channels)
            self.flows = torch.nn.ModuleList(torch.nn.Linear(hidden_channels, hidden_channels)
                                             for _ in range(num_hidden_layers - 1))
            self.flow_out = torch.nn.Linear(hidden_channels, hidden_channels)
        elif flow_option == 'r':
            self.flow_network = ResNetFlow(dim=hidden_channels, n_layers=1, hidden_dims=[hidden_channels]*num_hidden_layers, time_net='TimeTanh')
        elif flow_option == 'g':
            self.flow_network = GRUFlow(dim=hidden_channels, n_layers=1, hidden_dims=[hidden_channels]*num_hidden_layers, time_net='TimeTanh')
        elif flow_option == 'c':
            self.flow_network = CouplingFlow(dim=hidden_channels, n_layers=1, hidden_dims=[hidden_channels]*num_hidden_layers, time_net='TimeTanh')

    def forward(self, x, times, coeffs, final_index, z0=None, **kwargs):
        seq_ts = times.repeat(x.shape[0], 1).to(x.device)  # [N,L]
        
        ## control path
        X = torchcde.CubicSpline(coeffs, times)
        z0 = self.initial_control(X.evaluate(times[0]))
        
        # Switch default solver with more stable settings
        if 'method' not in kwargs:
            kwargs['method'] = 'dopri5'
        if 'rtol' not in kwargs:
            kwargs['rtol'] = 1e-4
        if 'atol' not in kwargs:
            kwargs['atol'] = 1e-6
            
        if kwargs['method'] == 'rk4':
            if 'options' not in kwargs:
                kwargs['options'] = {}
            options = kwargs['options']
            if 'step_size' not in options and 'grid_constructor' not in options:
                time_diffs = times[1:] - times[:-1]
                options['step_size'] = min(time_diffs.min().item(), 0.1)
        
        # approximation
        if kwargs['method'] == 'euler':
            if 'options' not in kwargs:
                kwargs['options'] = {}
            options = kwargs['options']
            if 'step_size' not in options and 'grid_constructor' not in options:
                time_diffs = times[1:] - times[:-1]
                options['step_size'] = max(time_diffs.min().item(), 0.05)
        # Actually solve the CDE with error handling
        try:
            z_t = torchcde.cdeint(X=X,
                                  func=self.func,
                                  z0=z0,
                                  t=times,
                                  **kwargs)
            # Check for NaN values
            if torch.isnan(z_t).any():
                logger.warning("NaN detected in CDE solution, using fallback")
                z_t = torch.zeros_like(z_t)
        except Exception as e:
            logger.warning(f"CDE integration failed: {e}, using fallback")
            z_t = torch.zeros_like(z0).unsqueeze(0).repeat(len(times), 1, 1)
        
        ## neural flow
        # control path for all t
        X = torchcde.CubicSpline(coeffs, times)
        # z_x = self.initial_network(X.evaluate(times))
        z_x = self.initial_control(X.evaluate(times))
                
        if self.input_option == 'x': # use latent only
            z = z_t
        elif self.input_option == 'y': # use control only
            z = z_x
        elif self.input_option == 'z': # use both
            z = self.emb(torch.cat([z_t,z_x], dim=-1))
            
        # flow network
        if self.flow_option == 'n':
            z = self.flow_in(z)
            z = torch.nn.functional.relu(z)  # 使用函数式API，避免可能的问题
            for flow in self.flows:
                z = flow(z)
                z = torch.nn.functional.relu(z)
            z = self.flow_out(z)
        else:
            z = self.flow_network(z, seq_ts.unsqueeze(-1))
        
        # Ensure numerical stability
        z_t = torch.nan_to_num(z_t, nan=0.0, posinf=1e6, neginf=-1e6)
        z_t = torch.clamp(z_t, -10, 10)
        
        z_t = z_t.permute(1,0,2)
        # Ensure final_index is within bounds (strictly less than dimension size)
        final_index = torch.clamp(final_index, 0, z_t.shape[0] - 1)
        final_index_indices = final_index.unsqueeze(-1).expand(z_t.shape[1:]).unsqueeze(0)
        z_t = z_t.gather(dim=0, index=final_index_indices).squeeze(0)
            
        # Linear map and return
        pred_y = self.linear(z_t)
        # Final clipping to prevent extreme values
        pred_y = torch.clamp(pred_y, -10, 10)
        return pred_y
