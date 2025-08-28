import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import ResidualBlock, DownBlock, UpBlock, TimeEmbedding


class UGnet(nn.Module):
    """UGnet: Unified Graph Network for diffusion-based time series modeling."""
    
    def __init__(
        self,
        input_dim=1,
        hidden_dim=64,
        num_layers=4,
        num_nodes=None,
        adj_matrix=None,
        dropout=0.1,
        time_embed_dim=128,
        node_embed_dim=32,
        pos_embed_dim=32,
    ):
        super(UGnet, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_nodes = num_nodes
        self.adj_matrix = adj_matrix
        self.dropout = dropout
        
        # Time embedding for diffusion timesteps
        self.time_embed = TimeEmbedding(time_embed_dim)
        self.time_proj = nn.Linear(time_embed_dim, hidden_dim)
        
        # Node embedding (if num_nodes is provided)
        if num_nodes is not None:
            self.node_embed = nn.Embedding(num_nodes, node_embed_dim)
            self.node_proj = nn.Linear(node_embed_dim, hidden_dim)
        else:
            self.node_embed = None
            
        # Positional embedding
        self.pos_embed_dim = pos_embed_dim
        self.pos_proj = nn.Linear(pos_embed_dim, hidden_dim)
        
        # Input projection
        self.input_proj = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)
        
        # Encoder blocks
        self.encoder_blocks = nn.ModuleList()
        in_channels = hidden_dim
        for i in range(num_layers):
            out_channels = hidden_dim * (2 ** i)
            self.encoder_blocks.append(
                DownBlock(in_channels, out_channels, adj_matrix, dropout)
            )
            in_channels = out_channels
            
        # Middle block
        self.middle_block = ResidualBlock(in_channels, adj_matrix, dropout=dropout)
        
        # Decoder blocks
        self.decoder_blocks = nn.ModuleList()
        for i in range(num_layers):
            out_channels = hidden_dim * (2 ** (num_layers - i - 2)) if i < num_layers - 1 else hidden_dim
            self.decoder_blocks.append(
                UpBlock(in_channels, out_channels, adj_matrix, dropout)
            )
            in_channels = out_channels
            
        # Output projection
        self.output_proj = nn.Conv2d(hidden_dim, input_dim, kernel_size=1)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0, 0.01)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
                
    def forward(self, x, t, node_features=None, pos_features=None, adj_matrix=None):
        """
        Forward pass of UGnet.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim, num_nodes, seq_len)
            t: Timestep tensor of shape (batch_size,)
            node_features: Node features tensor of shape (batch_size, num_nodes, node_dim)
            pos_features: Positional features tensor of shape (batch_size, num_nodes, seq_len, pos_dim)
            adj_matrix: Adjacency matrix of shape (num_nodes, num_nodes)
            
        Returns:
            Output tensor of shape (batch_size, input_dim, num_nodes, seq_len)
        """
        batch_size, input_dim, num_nodes, seq_len = x.shape
        
        # Use provided adjacency matrix or default
        if adj_matrix is None:
            adj_matrix = self.adj_matrix
            
        # Time embedding
        t_embed = self.time_embed(t)  # (batch_size, time_embed_dim)
        t_embed = self.time_proj(t_embed)  # (batch_size, hidden_dim)
        t_embed = t_embed.unsqueeze(-1).unsqueeze(-1)  # (batch_size, hidden_dim, 1, 1)
        
        # Input projection
        h = self.input_proj(x)  # (batch_size, hidden_dim, num_nodes, seq_len)
        
        # Add time embedding
        h = h + t_embed
        
        # Add node embedding if available
        if self.node_embed is not None and node_features is not None:
            if node_features.dtype == torch.long:
                # Node indices
                node_embed = self.node_embed(node_features)  # (batch_size, num_nodes, node_embed_dim)
            else:
                # Node features
                node_embed = node_features
            node_embed = self.node_proj(node_embed)  # (batch_size, num_nodes, hidden_dim)
            node_embed = node_embed.permute(0, 2, 1).unsqueeze(-1)  # (batch_size, hidden_dim, num_nodes, 1)
            h = h + node_embed
            
        # Add positional embedding if available
        if pos_features is not None:
            pos_embed = self.pos_proj(pos_features)  # (batch_size, num_nodes, seq_len, hidden_dim)
            pos_embed = pos_embed.permute(0, 3, 1, 2)  # (batch_size, hidden_dim, num_nodes, seq_len)
            h = h + pos_embed
            
        # Encoder
        encoder_outputs = []
        for block in self.encoder_blocks:
            encoder_outputs.append(h)
            h = block(h, adj_matrix)
            
        # Middle block
        h = self.middle_block(h, adj_matrix)
        
        # Decoder with skip connections
        for i, block in enumerate(self.decoder_blocks):
            h = block(h, adj_matrix)
            if i < len(encoder_outputs):
                skip = encoder_outputs[-(i+1)]
                # Ensure shapes match for skip connection
                if h.shape != skip.shape:
                    # Resize h to match skip if needed
                    h = F.interpolate(h, size=skip.shape[2:], mode='bilinear', align_corners=False)
                h = h + skip
                
        # Output projection
        output = self.output_proj(h)
        
        return output
        
    def get_num_params(self):
        """Get number of parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)