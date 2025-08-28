import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, max_time=20000, n_dim=10):
        super().__init__()
        self._num_timescales = n_dim // 2
        timescales = max_time ** torch.linspace(0, 1, self._num_timescales)
        self.register_buffer('timescales', timescales)

    def forward(self, times):
        scaled_time = times.unsqueeze(-1) / self.timescales.view(1, 1, -1)
        return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=-1)


class PaddedToSegments(nn.Module):
    def forward(self, inputs, mask):
        """
        inputs : [batch_size, seq_len, features]
        mask   : [batch_size, seq_len] (bool)
        Returns:
          collected : [total_valid, features]
          segment_ids : [total_valid] (corresponding to original batch index)
        """
        batch_indices = torch.nonzero(mask, as_tuple=True)[0]  # [total_valid]
        seq_indices = torch.nonzero(mask, as_tuple=True)[1]  # [total_valid]

        collected = inputs[batch_indices, seq_indices]  # [total_valid, features]
        segment_ids = batch_indices

        # must ensure segment_ids is continuous sorted
        sorted_idx = torch.argsort(segment_ids)
        return collected[sorted_idx], segment_ids[sorted_idx]


class SetAttentionLayer(nn.Module):
    def __init__(self, n_layers=2, width=128, latent_width=128,
                 aggregation_function='mean',
                 dot_prod_dim=128, n_heads=4, attn_dropout=0.3):
        super().__init__()
        assert latent_width == n_heads * dot_prod_dim, "latent_width must be equal to n_heads * dot_prod_dim"

        self.n_heads = n_heads
        self.dot_prod_dim = dot_prod_dim
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.aggregation_function = aggregation_function

        # Ψ network - process input features
        layers = []
        for i in range(n_layers):
            layers.extend([
                nn.Linear(latent_width if i > 0 else latent_width, width),
                nn.LayerNorm(width),
                nn.ReLU()
            ])
        layers.append(nn.Linear(width, latent_width))
        self.psi = nn.Sequential(*layers)
        
        # Rho network - process aggregated features
        self.rho = nn.Sequential(
            nn.Linear(latent_width, latent_width),
            nn.LayerNorm(latent_width),
            nn.ReLU()
        )

        # attention parameters
        self.W_k = nn.Linear(latent_width * 2, latent_width)  # receive concatenated [encoded, agg_scattered]
        self.W_q = nn.Parameter(torch.zeros(n_heads, dot_prod_dim))

        # initialization
        nn.init.xavier_uniform_(self.W_k.weight, gain=1 / math.sqrt(2))
        nn.init.zeros_(self.W_k.bias)

    def forward(self, inputs, segment_ids):
        """
        inputs : [total_valid, latent_width]
        segment_ids : [total_valid]
        """
        # calculate encoded features for each sample
        encoded = self.psi(inputs)  # [N, latent_width]
        
        # calculate aggregated features for each segment
        unique_segments = torch.unique(segment_ids)
        agg = torch.zeros((len(unique_segments), encoded.size(1)), device=encoded.device)
        
        for i, seg_id in enumerate(unique_segments):
            mask = (segment_ids == seg_id)
            if mask.any():
                if self.aggregation_function == 'mean':
                    agg[i] = encoded[mask].mean(dim=0)
                elif self.aggregation_function == 'max':
                    agg[i] = encoded[mask].max(dim=0)[0]
                elif self.aggregation_function == 'sum':
                    agg[i] = encoded[mask].sum(dim=0)
        
        # apply rho network
        agg = self.rho(agg)
        
        # scatter aggregated features back to original positions
        agg_scattered = torch.zeros_like(encoded)
        for i, seg_id in enumerate(unique_segments):
            mask = (segment_ids == seg_id)
            agg_scattered[mask] = agg[i]
        
        # merge original features and aggregated features
        combined = torch.cat([inputs, agg_scattered], dim=-1)
        
        # generate K
        keys = self.W_k(combined)  # [N, latent_width]
        
        # calculate for each attention head
        outputs = []
        for head_idx in range(self.n_heads):
            # extract feature subset of current head
            head_dim = self.dot_prod_dim
            start_idx = head_idx * head_dim
            end_idx = (head_idx + 1) * head_dim
            head_keys = keys[:, start_idx:end_idx]  # [N, dot_prod_dim]
            head_query = self.W_q[head_idx]  # [dot_prod_dim]
            
            # calculate attention scores
            attn = torch.matmul(head_keys, head_query) / (self.dot_prod_dim ** 0.5)  # [N]
            attn = self.attn_dropout(attn)
            
            # apply segment softmax
            attn_weights = segment_softmax(attn, segment_ids)  # [N]
            
            # weighted encoding
            weighted_enc = encoded * attn_weights.unsqueeze(-1)  # [N, latent_width]
            outputs.append(weighted_enc)
        
        # concatenate results of all heads
        return torch.cat(outputs, dim=-1)  # [N, latent_width*n_heads]


def segment_softmax(data, segment_ids, eps=1e-7):
    """
    apply softmax to each segment
    
    data : [N] input data
    segment_ids : [N] segment ID of each element
    """
    # get unique segment IDs
    unique_segments = torch.unique(segment_ids)
    
    # initialize result tensor
    result = torch.zeros_like(data)
    
    # calculate softmax for each segment
    for seg_id in unique_segments:
        mask = (segment_ids == seg_id)
        segment_data = data[mask]
        
        # calculate softmax: exp(x - max(x)) / sum(exp(x - max(x)))
        max_val = segment_data.max()
        exp_vals = torch.exp(segment_data - max_val)
        softmax_vals = exp_vals / (exp_vals.sum() + eps)
        
        # put results back to original positions
        result[mask] = softmax_vals
    
    return result


class DeepSetAttentionModel(nn.Module):
    def __init__(self, n_features, n_classes, n_phi_layers=3, phi_width=32,
                 n_psi_layers=2, psi_width=64, n_heads=4, dot_prod_dim=128,
                 max_timescale=100.0, n_positional_dims=4, n_modalities=None):
        super().__init__()
        assert n_positional_dims % 2 == 0, "n_positional_dims must be even"

        # key dimension calculation
        self.latent_width = n_heads * dot_prod_dim
        self.n_modalities = n_features if n_modalities is None else n_modalities

        # module definition
        self.position_enc = PositionalEncoding(max_timescale, n_positional_dims)
        self.to_segments = PaddedToSegments()

        # input feature dimension calculation
        self.input_dim = n_features + n_positional_dims
        if n_modalities is not None:
            self.input_dim += n_modalities  # add one-hot encoding for measurement types

        # Φ network (encode original features)
        phi_layers = []
        for i in range(n_phi_layers):
            phi_layers.extend([
                nn.Linear(self.input_dim if i == 0 else phi_width, phi_width),
                nn.LayerNorm(phi_width),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
        phi_layers.append(nn.Linear(phi_width, self.latent_width))
        self.phi = nn.Sequential(*phi_layers)

        # attention layer
        self.attention = SetAttentionLayer(
            n_layers=n_psi_layers,
            width=psi_width,
            latent_width=self.latent_width,
            dot_prod_dim=dot_prod_dim,
            n_heads=n_heads,
            aggregation_function='mean',
            attn_dropout=0.2
        )

        # output layer
        self.rho = nn.Sequential(
            nn.Linear(self.latent_width * n_heads, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_classes)
        )

    def forward(self, time_steps, X, lengths, measurements=None):
        """
        time_steps : [batch_size, seq_len]
        X          : [batch_size, seq_len, n_features]
        lengths    : [batch_size]
        measurements: [batch_size, seq_len] 可选，表示每个时间点的测量类型
        """
        batch_size = X.shape[0]
        
        # position encoding
        time_enc = self.position_enc(time_steps)  # [batch_size, seq_len, pos_dim]

        # if measurements are provided, use one-hot encoding
        if measurements is not None:
            # ensure measurements are less than the number of categories
            measurements_clamped = torch.clamp(measurements, 0, self.n_modalities - 1)
            # ensure measurements_clamped has the same dimensions as X
            if len(measurements_clamped.shape) != 2:
                measurements_clamped = measurements_clamped.reshape(batch_size, -1)
                # if lengths do not match, clip or pad
                if measurements_clamped.shape[1] != X.shape[1]:
                    if measurements_clamped.shape[1] > X.shape[1]:
                        measurements_clamped = measurements_clamped[:, :X.shape[1]]
                    else:
                        padding = torch.zeros(batch_size, X.shape[1] - measurements_clamped.shape[1], device=measurements_clamped.device)
                        measurements_clamped = torch.cat([measurements_clamped, padding], dim=1)
            
            transformed_measurements = F.one_hot(
                measurements_clamped.long(), self.n_modalities
            ).float()  # [batch_size, seq_len, n_modalities]
            
            combined = torch.cat([X, time_enc, transformed_measurements], dim=-1)
        else:
            combined = torch.cat([X, time_enc], dim=-1)  # [batch_size, seq_len, n_features+pos_dim]

        # generate mask
        mask = torch.arange(combined.size(1), device=lengths.device)[None, :] < lengths[:, None]  # [batch_size, seq_len]

        # convert to segment representation
        values, segment_ids = self.to_segments(combined, mask)  # [total_valid, features], [total_valid]

        # feature encoding
        encoded = self.phi(values)  # [total_valid, latent_width]

        # attention processing
        attended = self.attention(encoded, segment_ids)  # [total_valid, latent_width*n_heads]

        # use remapped segment_ids for safe aggregation
        unique_ids, inverse_indices = torch.unique(segment_ids, return_inverse=True)
        remapped_segment_ids = inverse_indices
        
        # ensure batch size matches
        result = torch.zeros(max(batch_size, len(unique_ids)), attended.size(1), device=attended.device)
        
        # aggregate for each segment
        for i in range(len(unique_ids)):
            mask = (remapped_segment_ids == i)
            if mask.any():
                result[i] = attended[mask].sum(dim=0)
        
        # only keep results within batch size
        result = result[:batch_size]
                
        return self.rho(result)  # [batch_size, n_classes]
