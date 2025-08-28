#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
mTAN Encoder-Decoder Core Implementation

This module implements the core encoder-decoder classification model for mTAN,
corresponding to the tan_classification.py in the original mTAN repository.
"""

# @FileName  :_tan_core.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pyists.net.modules.mtan import MtanRNNEncoder, MtanRNNDecoder, MtanClassifier, MtanActivityEncoder, MtanClassifEncoder


class _MtanEncDecClassifier(nn.Module):
    """Internal mTAN Encoder-Decoder Classifier
    
    This class implements the core encoder-decoder classification model,
    similar to the tan_classification.py in the original mTAN repository.
    It includes both reconstruction loss and classification loss.
    """
    
    def __init__(
            self,
            n_features: int,
            rec_hidden: int = 32,
            gen_hidden: int = 50,
            latent_dim: int = 32,
            n_classes: int = 2,
            n_heads: int = 1,
            embed_time: int = 128,
            query: torch.Tensor = torch.linspace(0, 1., 128),
            learn_emb: bool = False,
            freq: float = 10.0,
            k_iwae: int = 10,
            alpha: float = 100.0,
            device: str = 'cuda',
            dropout: float = 0.0,
            static_dim: int = 0,
    ):
        super(_MtanEncDecClassifier, self).__init__()
        
        self.n_features = n_features
        self.rec_hidden = rec_hidden
        self.gen_hidden = gen_hidden
        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.n_heads = n_heads
        self.embed_time = embed_time
        self.query = query
        self.learn_emb = learn_emb
        self.freq = freq
        self.k_iwae = k_iwae
        self.alpha = alpha
        self.device = device
        self.dropout = dropout
        self.static_dim = static_dim
        
        # Initialize encoder (corresponds to enc_mtan_rnn in original)
        self.encoder = MtanRNNEncoder(
            n_features=n_features,  # Will concatenate X + missing_mask in forward
            query=query,
            latent_dim=latent_dim * 2,  # mean + logvar
            d_hidden=rec_hidden,
            embed_time=embed_time,
            n_heads=n_heads,
            learn_emb=learn_emb,
            device=device
        )
        
        # Initialize decoder (corresponds to dec_mtan_rnn in original)
        self.decoder = MtanRNNDecoder(
            n_features=n_features,
            query=query,
            latent_dim=latent_dim,
            d_hidden=gen_hidden,
            embed_time=embed_time,
            n_heads=n_heads,
            learn_emb=learn_emb,
            device=device
        )
        
        # Initialize classifier (corresponds to create_classifier in original)
        self.classifier = MtanClassifier(
            latent_dim=latent_dim,
            nhidden=rec_hidden,
            n_classes=n_classes,
            static_dim=self.static_dim
        )
        
        # Move to device
        self.to(device)
    
    def compute_losses(self, observed_data, observed_mask, pred_x, qz0_mean, qz0_logvar):
        """Compute reconstruction and KL losses
        
        This function computes the losses similar to utils.compute_losses in the original implementation.
        """
        # Compute log likelihood
        noise_std = 0.1  # Standard noise std used in original implementation
        
        # pred_x shape: [k_iwae, batch_size, seq_len, n_features]
        # observed_data shape: [batch_size, seq_len, n_features]
        # observed_mask shape: [batch_size, seq_len, n_features]
        
        # Expand observed data and mask to match pred_x
        observed_data_expanded = observed_data.unsqueeze(0).expand_as(pred_x)
        observed_mask_expanded = observed_mask.unsqueeze(0).expand_as(pred_x)
        
        # Compute Gaussian log likelihood
        logpx = -0.5 * torch.log(2 * np.pi * noise_std**2) - \
                0.5 * ((pred_x - observed_data_expanded) ** 2) / (noise_std**2)
        
        # Apply mask and sum over features and time steps
        logpx = (logpx * observed_mask_expanded).sum(-1).sum(-1)  # [k_iwae, batch_size]
        
        # Compute analytic KL divergence
        analytic_kl = -0.5 * torch.sum(1 + qz0_logvar - qz0_mean.pow(2) - qz0_logvar.exp(), dim=-1)  # [batch_size, seq_len]
        analytic_kl = analytic_kl.sum(-1)  # [batch_size]
        
        return logpx, analytic_kl
    
    def forward(self, inputs, training=True):
        X = inputs["X"]
        missing_mask = inputs["missing_mask"]
        time_steps = inputs["time_steps"]
        
        batch_size = X.shape[0]
        
        # Concatenate X and missing_mask as encoder input
        encoder_input = torch.cat([X, missing_mask], dim=-1)
        
        # Encode
        encoder_output = self.encoder(encoder_input, time_steps)
        
        # Split into mean and logvar
        qz0_mean = encoder_output[:, :, :self.latent_dim]
        qz0_logvar = encoder_output[:, :, self.latent_dim:]
        
        if training:
            # Sample latent variables using reparameterization trick
            epsilon = torch.randn(self.k_iwae, qz0_mean.shape[0], qz0_mean.shape[1], qz0_mean.shape[2]).to(self.device)
            z0 = epsilon * torch.exp(0.5 * qz0_logvar) + qz0_mean
            z0 = z0.view(-1, qz0_mean.shape[1], qz0_mean.shape[2])  # [k_iwae * batch_size, seq_len, latent_dim]
            
            # Classify
            if self.static_dim > 0:
                static = inputs["static"]
            else:
                static = None
            classification_pred = self.classifier(z0, static)
            
            # Decode
            time_steps_expanded = time_steps.unsqueeze(0).repeat(self.k_iwae, 1, 1).view(-1, time_steps.shape[1])
            reconstruction_pred = self.decoder(z0, time_steps_expanded)
            reconstruction_pred = reconstruction_pred.view(self.k_iwae, batch_size, reconstruction_pred.shape[1], reconstruction_pred.shape[2])
            
            # Compute losses
            logpx, analytic_kl = self.compute_losses(X, missing_mask, reconstruction_pred, qz0_mean, qz0_logvar)
            
            # Reconstruction loss (negative ELBO)
            kl_coef = 1.0  # Can be made configurable
            recon_loss = -(torch.logsumexp(logpx - kl_coef * analytic_kl, dim=0).mean(0) - np.log(self.k_iwae))
            
            # Classification loss
            if "label" in inputs:
                label = inputs["label"]
                label_expanded = label.unsqueeze(0).repeat_interleave(self.k_iwae, 0).view(-1)
                classification_loss = F.cross_entropy(classification_pred, label_expanded)
                
                # Combined loss
                total_loss = recon_loss + self.alpha * classification_loss
                
                return {
                    "classification_pred": classification_pred,
                    "reconstruction_pred": reconstruction_pred.mean(0),  # Average over IWAE samples
                    "classification_loss": classification_loss,
                    "reconstruction_loss": recon_loss,
                    "total_loss": total_loss
                }
            else:
                return {
                    "classification_pred": classification_pred,
                    "reconstruction_pred": reconstruction_pred.mean(0),
                    "reconstruction_loss": recon_loss
                }
        else:
            # During inference, use mean of latent distribution
            z0 = qz0_mean
            
            # Classify
            classification_pred = self.classifier(z0)
            
            # Decode
            reconstruction_pred = self.decoder(z0, time_steps)
            
            return {
                "classification_pred": classification_pred,
                "reconstruction_pred": reconstruction_pred
            }
            
class _MtanEncClassifier(nn.Module):
    """Internal mTAN Encoder-only Classifier
    
    This class implements the core encoder-only classification model.
    """
    
    def __init__(
            self,
            n_features: int,
            rec_hidden: int = 32,
            n_classes: int = 2,
            n_heads: int = 1,
            embed_time: int = 128,
            query: torch.Tensor = torch.linspace(0, 1., 128),
            learn_emb: bool = False,
            freq: float = 10.0,
            encoder_type: str = 'mtan_enc',
            static_dim: int = 0,
            device: str = 'cuda',
            dropout: float = 0.0
    ):
        super(_MtanEncClassifier, self).__init__()
        
        self.n_features = n_features
        self.rec_hidden = rec_hidden
        self.n_classes = n_classes
        self.n_heads = n_heads
        self.embed_time = embed_time
        self.query = query
        self.learn_emb = learn_emb
        self.freq = freq
        self.encoder_type = encoder_type
        self.static_dim = static_dim
        self.device = device
        
        # Create encoder based on type
        if encoder_type == 'mtan_enc':
            self.encoder = MtanClassifEncoder(
                input_dim=n_features,
                query=torch.linspace(0, 1.0, 128),
                nhidden=rec_hidden,
                embed_time=embed_time,
                num_heads=n_heads,
                learn_emb=learn_emb,
                freq=freq,
                device=device,
                n_classes=n_classes,
                dropout=dropout
            )
        elif encoder_type == 'mtan_enc_activity':
            self.encoder = MtanActivityEncoder(
                input_dim=n_features,
                nhidden=rec_hidden,
                embed_time=embed_time,
                num_heads=n_heads,
                learn_emb=learn_emb,
                freq=freq,
                device=device,
                n_classes=n_classes,
                dropout=dropout
            )
        else:
            raise ValueError(f"Unsupported encoder type: {encoder_type}")
        
        if self.static_dim > 0:
            in_dim = rec_hidden + self.static_dim
        else:
            in_dim = rec_hidden

        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 300),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(300, 300),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(300, n_classes)
        )
    
    def forward(self, inputs: dict, training: bool = True) -> dict:
        """Forward pass
        
        Args:
            observed_data: Input data tensor
            observed_mask: Mask tensor indicating observed values
            observed_tp: Time points tensor
            mode: 'train', 'val', or 'test'
            
        Returns:
            dict: Dictionary containing predictions and losses
        """
        time_steps, X, missing_mask = inputs['time_steps'], inputs['X'], inputs['missing_mask']
        if self.encoder_type == 'mtan_enc_activity':
            # For activity encoder, concatenate data and mask
            encoder_input = torch.cat([X, missing_mask], dim=-1)
            hidden = self.encoder(encoder_input, time_steps)
        else:
            # For classification encoder, concatenate data and mask
            encoder_input = torch.cat([X, missing_mask], dim=-1)
            hidden = self.encoder(encoder_input, time_steps)
        if self.static_dim > 0:
            static_emb = inputs['static']
            hidden = torch.cat([hidden, static_emb], dim=-1)
        classification_pred = self.classifier(hidden)
        results = {"classification_pred": classification_pred}
        
        if training:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"])
            results["loss"] = classification_loss
        
        return results