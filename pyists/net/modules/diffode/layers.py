import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SpatialBlock(nn.Module):
    """Spatial block for processing spatial features using graph convolution."""
    
    def __init__(self, in_channels, out_channels, adj_matrix=None):
        super(SpatialBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.adj_matrix = adj_matrix
        
        # Graph convolution layers
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm1d(out_channels)
        
    def forward(self, x, adj_matrix=None):
        """
        Args:
            x: Input tensor of shape (batch_size, in_channels, num_nodes)
            adj_matrix: Adjacency matrix of shape (num_nodes, num_nodes)
        """
        if adj_matrix is None:
            adj_matrix = self.adj_matrix
            
        if adj_matrix is not None:
            # Graph convolution: X' = AXW
            # x: (batch_size, in_channels, num_nodes)
            # adj_matrix: (num_nodes, num_nodes)
            # Handle dimension mismatch by adapting adj_matrix to x's spatial dimension
            batch_size, in_channels, current_num_nodes = x.shape
            original_num_nodes = adj_matrix.shape[0]
            
            if current_num_nodes != original_num_nodes:
                # Resize adj_matrix to match current spatial dimension
                # Use interpolation for resizing
                adj_matrix_resized = F.interpolate(
                    adj_matrix.unsqueeze(0).unsqueeze(0).float(),
                    size=(current_num_nodes, current_num_nodes),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0).squeeze(0)
                # Normalize to maintain adjacency matrix properties
                adj_matrix_resized = torch.softmax(adj_matrix_resized, dim=-1)
            else:
                adj_matrix_resized = adj_matrix
            
            # Apply graph convolution
            x_conv = torch.einsum('bcn,nm->bcm', x, adj_matrix_resized)
            x_conv = self.conv1(x_conv)
        else:
            x_conv = self.conv1(x)
            
        # Residual connection
        x_res = self.conv2(x)
        
        # Combine and normalize
        out = self.bn(x_conv + x_res)
        return F.relu(out)


class TcnBlock(nn.Module):
    """Temporal Convolutional Network block for processing temporal features."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.1):
        super(TcnBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, 
                              padding=(kernel_size-1)*dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                              padding=(kernel_size-1)*dilation, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Residual connection
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, in_channels, seq_len)
        """
        residual = self.residual(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        
        # Remove extra padding
        if out.size(2) > residual.size(2):
            out = out[:, :, :residual.size(2)]
            
        return F.relu(out + residual)


class ResidualBlock(nn.Module):
    """Residual block combining spatial and temporal processing."""
    
    def __init__(self, channels, adj_matrix=None, kernel_size=3, dilation=1, dropout=0.1):
        super(ResidualBlock, self).__init__()
        self.spatial_block = SpatialBlock(channels, channels, adj_matrix)
        self.tcn_block = TcnBlock(channels, channels, kernel_size, dilation, dropout)
        
    def forward(self, x, adj_matrix=None):
        """
        Args:
            x: Input tensor of shape (batch_size, channels, num_nodes, seq_len)
        """
        batch_size, channels, num_nodes, seq_len = x.shape
        
        # Spatial processing: (batch_size, channels, num_nodes, seq_len) -> (batch_size*seq_len, channels, num_nodes)
        x_spatial = x.permute(0, 3, 1, 2).contiguous().view(-1, channels, num_nodes)
        x_spatial = self.spatial_block(x_spatial, adj_matrix)
        x_spatial = x_spatial.view(batch_size, seq_len, channels, num_nodes).permute(0, 2, 3, 1)
        
        # Temporal processing: (batch_size, channels, num_nodes, seq_len) -> (batch_size*num_nodes, channels, seq_len)
        x_temporal = x_spatial.permute(0, 2, 1, 3).contiguous().view(-1, channels, seq_len)
        x_temporal = self.tcn_block(x_temporal)
        x_temporal = x_temporal.view(batch_size, num_nodes, channels, seq_len).permute(0, 2, 1, 3)
        
        return x_temporal


class DownBlock(nn.Module):
    """Downsampling block for encoder."""
    
    def __init__(self, in_channels, out_channels, adj_matrix=None, dropout=0.1):
        super(DownBlock, self).__init__()
        self.residual_block = ResidualBlock(in_channels, adj_matrix, dropout=dropout)
        self.downsample = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x, adj_matrix=None):
        """
        Args:
            x: Input tensor of shape (batch_size, channels, num_nodes, seq_len)
        """
        # Apply residual block
        x = self.residual_block(x, adj_matrix)
        
        # Downsample
        x = F.relu(self.bn(self.downsample(x)))
        
        return x


class UpBlock(nn.Module):
    """Upsampling block for decoder."""
    
    def __init__(self, in_channels, out_channels, adj_matrix=None, dropout=0.1):
        super(UpBlock, self).__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.residual_block = ResidualBlock(out_channels, adj_matrix, dropout=dropout)
        
    def forward(self, x, adj_matrix=None):
        """
        Args:
            x: Input tensor of shape (batch_size, channels, num_nodes, seq_len)
        """
        # Upsample
        x = F.relu(self.bn(self.upsample(x)))
        
        # Apply residual block
        x = self.residual_block(x, adj_matrix)
        
        return x


class TimeEmbedding(nn.Module):
    """Time embedding for diffusion timesteps."""
    
    def __init__(self, dim):
        super(TimeEmbedding, self).__init__()
        self.dim = dim
        
    def forward(self, t):
        """
        Args:
            t: Timestep tensor of shape (batch_size,)
        """
        device = t.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings