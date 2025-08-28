"""MTAN Classifier Module

This module implements the classifier component for MTAN (Multi-Time Attention Network).
It corresponds to the create_classifier class in the original MTAN implementation.
"""


import torch
import torch.nn as nn


class MtanClassifier(nn.Module):
    """MTAN Classifier
    
    This class implements the classifier component of MTAN, which takes
    latent representations and produces classification predictions.
    It corresponds to the create_classifier class in the original implementation.
    
    Args:
        latent_dim (int): Dimension of the latent representation
        nhidden (int): Hidden dimension for GRU and intermediate layers. Default: 16
        n_classes (int): Number of output classes. Default: 2
    """
    
    def __init__(self, latent_dim: int, nhidden: int = 16, n_classes: int = 2, static_dim: int = 0):
        super(MtanClassifier, self).__init__()
        self.static_dim = static_dim
        self.gru_rnn = nn.GRU(latent_dim, nhidden, batch_first=True)
        if static_dim > 0:
            in_dim = latent_dim + static_dim
        else:
            in_dim = latent_dim
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 300),
            nn.ReLU(),
            nn.Linear(300, 300),
            nn.ReLU(),
            nn.Linear(300, n_classes)
        )
    
    def forward(self, z: torch.Tensor, static=None) -> torch.Tensor:
        """Forward pass
        
        Args:
            z (torch.Tensor): Latent representation tensor of shape [batch_size, seq_len, latent_dim]
            static (torch.Tensor): Static feature tensor of shape [batch_size, static_dim]. Default: None

        Returns:
            torch.Tensor: Classification logits of shape [batch_size, n_classes]
        """
        _, out = self.gru_rnn(z)
        if self.static_dim > 0:
            out = torch.cat([out.squeeze(0), static], dim=-1)
        return self.classifier(out)
