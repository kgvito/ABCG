"""
BackboneGRUD implementation with support for empirical mean and LOCF filling.
"""
from typing import Tuple

import torch
import torch.nn as nn

from .layers import GRUDCell
from typing import List, Optional


class BackboneGRUD(nn.Module):
    def __init__(self, n_features, hidden_size, dropout):
        super(BackboneGRUD, self).__init__()
        self.cell = GRUDCell(n_features, hidden_size, dropout)

    def forward(self, X, missing_mask, deltas, empirical_mean=None, X_filledLOCF=None):
        """
        Forward pass of the GRU-D backbone.
        
        Parameters
        ----------
        X : torch.Tensor
            Input tensor with shape [batch_size, seq_len, n_features]
        missing_mask : torch.Tensor
            Mask tensor with shape [batch_size, seq_len, n_features], 1 for observed, 0 for missing
        deltas : torch.Tensor
            Time gaps tensor with shape [batch_size, seq_len, n_features]
        empirical_mean : torch.Tensor, optional
            Empirical mean of features with shape [n_features]
        X_filledLOCF : torch.Tensor, optional
            Input tensor filled with LOCF method, shape [batch_size, seq_len, n_features]
            
        Returns
        -------
        torch.Tensor
            Hidden states with shape [batch_size, seq_len, hidden_size]
        Tuple
            Final state of the GRU-D cell
        """
        batch_size, seq_len, n_features = X.shape
        device = X.device
        
        # Initialize hidden state and previous input
        h = torch.zeros((batch_size, self.cell.hidden_size), device=device)
        x_prev = torch.zeros((batch_size, n_features), device=device)
        
        # If empirical mean is provided, use it to initialize x_prev
        if empirical_mean is not None:
            x_prev = empirical_mean.expand(batch_size, -1)
        
        # Preallocate outputs for efficiency
        outputs = X.new_empty(batch_size, seq_len, self.cell.hidden_size)
        state = (h, x_prev)

        # Reset dropout masks
        self.cell.reset_dropout_masks()
        
        # Process each time step
        for t in range(seq_len):
            x_t = X[:, t, :]
            m_t = missing_mask[:, t, :]
            d_t = deltas[:, t, :]

            if X_filledLOCF is not None:
                x_t = m_t * x_t + (1 - m_t) * X_filledLOCF[:, t, :]

            h_t, state = self.cell((x_t, m_t, d_t), state)
            outputs[:, t, :] = h_t
        
        return outputs, state
