"""The core wrapper assembles the submodules of DiffODE classification model
and takes over the forward progress of the algorithm.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from pyists.net.modules.diffode.ugnet import UGnet
from pyists.net.modules.diffode.scheduler import DDPMScheduler


class _DiffODE(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_classes: int,
        seq_len: int,
        num_nodes: int = None,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.1,
        time_embed_dim: int = 128,
        node_embed_dim: int = 32,
        pos_embed_dim: int = 32,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        static_dim: int = 0,
        class_weight=None,
    ):
        super().__init__()
        self.n_features = n_features
        self.n_classes = n_classes
        self.seq_len = seq_len
        self.num_nodes = num_nodes or 1  # Default to 1 if not specified
        self.hidden_dim = hidden_dim
        self.static_dim = static_dim
        self.class_weight = class_weight
        
        # Initialize adjacency matrix (identity matrix as default)
        self.register_buffer('adj_matrix', torch.eye(self.num_nodes))
        
        # DiffODE network
        self.diffode_net = UGnet(
            input_dim=n_features,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_nodes=self.num_nodes,
            adj_matrix=self.adj_matrix,
            dropout=dropout,
            time_embed_dim=time_embed_dim,
            node_embed_dim=node_embed_dim,
            pos_embed_dim=pos_embed_dim,
        )
        
        # DDPM scheduler
        self.scheduler = DDPMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule=beta_schedule,
            device=next(self.parameters()).device if len(list(self.parameters())) > 0 else "cpu"
        )
        
        # Feature encoder for classification
        self.feature_encoder = nn.Sequential(
            nn.Conv2d(n_features, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        
        # Static feature embedding if static features are provided
        if static_dim > 0:
            self.static_emb = nn.Sequential(
                nn.Linear(static_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            # Update classifier to include static features
            self.classifier = nn.Linear(hidden_dim * 2, n_classes)
        else:
            # Base classifier
            self.classifier = nn.Linear(hidden_dim, n_classes)
            
    def _prepare_input(self, X, missing_mask=None):
        """Prepare input tensor for DiffODE network.
        
        Args:
            X: Input tensor of shape (batch_size, seq_len, n_features)
            missing_mask: Missing value mask
            
        Returns:
            Prepared tensor of shape (batch_size, n_features, num_nodes, seq_len)
        """
        if len(X.shape) == 4:
            # If X has 4 dimensions, squeeze the extra dimension
            X = X.squeeze(1)  # Remove dimension at index 1
        batch_size, seq_len, n_features = X.shape
        
        # Handle missing values
        if missing_mask is not None:
            X = X * missing_mask  # Zero out missing values
            
        # Reshape to (batch_size, n_features, num_nodes, seq_len)
        # For time series classification, we treat each feature as a node
        if self.num_nodes == 1:
            # Single node case: keep all features, reshape to (batch_size, n_features, 1, seq_len)
            X = X.permute(0, 2, 1).unsqueeze(2)  # (batch_size, n_features, 1, seq_len)
        else:
            # Multi-node case: each feature is a node
            X = X.permute(0, 2, 1).unsqueeze(2)  # (batch_size, n_features, 1, seq_len)
            X = X.expand(-1, -1, self.num_nodes, -1)
            
        return X
        
    def forward(self, inputs: dict, training: bool = True) -> dict:
        """Forward processing of DiffODE.
        
        Parameters
        ----------
        inputs :
            The input data dictionary containing:
            - X: Input tensor with shape [batch_size, seq_len, n_features]
            - missing_mask: Mask tensor with shape [batch_size, seq_len, n_features]
            - deltas: Time gaps tensor (optional)
            - timestamps: Timestamps tensor (optional)
            - static: Static features (optional)
            - label: Classification labels (optional, only used during training)
            
        training :
            Whether in training mode.
            
        Returns
        -------
        dict,
            A dictionary includes all results.
        """
        # Extract inputs
        X = inputs["X"]
        missing_mask = inputs.get("missing_mask", None)
        batch_size = X.shape[0]
        
        # Prepare input for DiffODE network
        x_input = self._prepare_input(X, missing_mask)
        
        if training and "label" in inputs:
            # Training mode: add noise and predict it
            device = X.device
            
            # Sample random timesteps
            timesteps = torch.randint(
                0, self.scheduler.num_train_timesteps, (batch_size,), device=device
            ).long()
            
            # Add noise
            noise = torch.randn_like(x_input)
            noisy_input = self.scheduler.add_noise(x_input, noise, timesteps)
            
            # Predict noise
            noise_pred = self.diffode_net(
                noisy_input, 
                timesteps,
                node_features=None,
                pos_features=None,
                adj_matrix=self.adj_matrix
            )
            
            # Compute diffusion loss
            diffusion_loss = F.mse_loss(noise_pred, noise)
            
            # Extract features for classification
            with torch.no_grad():
                # Use clean input for feature extraction
                features = self.feature_encoder(x_input)
                
        else:
            # Inference mode: use clean input for feature extraction
            features = self.feature_encoder(x_input)
            diffusion_loss = None
            
        # Process static features if available
        if self.static_dim > 0 and "static" in inputs:
            static_emb = self.static_emb(inputs['static'])
            
            # Check if shapes are compatible for concatenation
            if features.shape[0] == static_emb.shape[0]:
                features = torch.cat((features, static_emb), dim=1)
                
        # Classification prediction
        classification_pred = self.classifier(features)
        
        # Prepare results
        results = {"classification_pred": classification_pred}
        
        # If in training mode and labels are provided, calculate total loss
        if training and "label" in inputs:
            classification_loss = F.cross_entropy(
                classification_pred, inputs["label"], weight=self.class_weight
            )
            
            # Combine losses
            total_loss = classification_loss
            if diffusion_loss is not None:
                total_loss = total_loss + 0.1 * diffusion_loss  # Weight diffusion loss
                
            results["loss"] = total_loss
            results["classification_loss"] = classification_loss
            if diffusion_loss is not None:
                results["diffusion_loss"] = diffusion_loss
                
        return results
        
    def generate_samples(self, shape, num_inference_steps=50, device=None):
        """Generate samples using the diffusion model.
        
        Args:
            shape: Shape of samples to generate
            num_inference_steps: Number of denoising steps
            device: Device to generate on
            
        Returns:
            Generated samples
        """
        if device is None:
            device = next(self.parameters()).device
            
        return self.scheduler.sample(
            self.diffode_net,
            shape,
            device=device,
            num_inference_steps=num_inference_steps,
            adj_matrix=self.adj_matrix
        )