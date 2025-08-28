"""

"""
import torch
from torch import nn

from pyists.net.modules.abcg.embedding import TimeEmbedding
from pyists.net.modules.abcg.mamba.mamba import MambaConfig, Mamba



class IrregularTimeAttentionLayer(nn.Module):
    def __init__(
            self,
            d_model,
            nhidden=32,
            num_heads=1,
            dropout=0.1,
            activate='gelu'
    ):
        super(IrregularTimeAttentionLayer, self).__init__()
        assert d_model % num_heads == 0

        self.activate = nn.GELU() if activate == 'gelu' else nn.ReLU()

        self.attention = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=num_heads, 
            dropout=dropout,
            batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(d_model, nhidden),
            self.activate,
            nn.Linear(nhidden, d_model)
        )

        self.h = num_heads
        self.nhidden = nhidden
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
    
    def _init_weights(self):
        # initialize linear layers in feedforward network
        if hasattr(self, 'ffn'):
            for m in self.ffn.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.constant_(m.bias, 0)
        
        # initialize LayerNorm layers
        if hasattr(self, 'layer_norm1'):
            nn.init.constant_(self.layer_norm1.weight, 1.0)
            nn.init.constant_(self.layer_norm1.bias, 0)
        if hasattr(self, 'layer_norm2'):
            nn.init.constant_(self.layer_norm2.weight, 1.0)
            nn.init.constant_(self.layer_norm2.bias, 0)

    def forward(self, query, key, value, mask=None):
        # pre-normalization
        value = self.layer_norm1(value)
        
        # apply attention
        x, attn = self.attention(query, key, value, attn_mask=mask)
        
        # residual connection
        x = value + x
        
        # feedforward network
        x = self.layer_norm2(x)    
        ff_output = self.ffn(x)
        
        # residual connection
        output = x + ff_output
        
        return output, attn


class IrregularTimeEncoderLayer(nn.Module):
    def __init__(
            self,
            n_features,
            n_hidden,
            d_model,
            activate="gelu",
            dropout=0.1,
            attention=None,
            rnn_layers=1,
            encoder_type="gru",
            t_embedding_type="enhanced",
    ):
        super(IrregularTimeEncoderLayer, self).__init__()

        self.attention = attention
        self.encoder_type = encoder_type

        if t_embedding_type == "enhanced":
            # use enhanced time encoding
            self.t2v_q = EnhancedTimeEmbedding(1, n_hidden, d_model, activate=activate)
            self.t2v_k = EnhancedTimeEmbedding(1, n_hidden, d_model, activate=activate)
        elif t_embedding_type == "timevector":
            self.t2v_q = TimeEmbedding(1, n_hidden, d_model, activate=activate)
            self.t2v_k = TimeEmbedding(1, n_hidden, d_model, activate=activate)
        else:
            raise ValueError(f"Invalid t_embedding_type: {t_embedding_type}")
        
        self.layer_norm = nn.LayerNorm(d_model)
        self.activate = nn.GELU if activate == "gelu" else nn.ReLU

        if self.encoder_type == "gru":
            # optional: add RNN layer to process time information
            self.encoder = nn.GRU(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=rnn_layers,
                batch_first=True,
                bidirectional=False,
            )
        elif self.encoder_type == "mamba":
            self.encoder = Mamba(
                MambaConfig(
                    d_model=d_model,
                    n_layers=rnn_layers,
                )
            )
        else:
            raise ValueError(f"Invalid encoder_type: {self.encoder_type}")
        
        # initialize weights
        self._init_weights()
        
    def _init_weights(self):
        # initialize LayerNorm
        if hasattr(self, 'layer_norm'):
            nn.init.constant_(self.layer_norm.weight, 1.0)
            nn.init.constant_(self.layer_norm.bias, 0)
        
        # initialize GRU
        if hasattr(self, 'encoder'):
            for name, param in self.encoder.named_parameters():
                if 'weight_ih' in name:
                    nn.init.xavier_uniform_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)

    def forward(self, x, time_steps, attn_mask=None):
        query = torch.linspace(0., 1., x.shape[1]).unsqueeze(0).unsqueeze(2).to(x.device)  # torch.Size([1,seq_len])
        query = query.repeat(x.shape[0], 1, 1)  # torch.Size([50,seq_len,1])
        query = self.t2v_q(query)  # torch.Size([1,seq_len,d_model])
        key = self.t2v_k(time_steps)  # torch.Size([batch_size,seq_len,d_model])
        x, attn = self.attention(query, key, x, attn_mask)  # torch.Size([50,256,2])
        if self.encoder_type == "gru":
            x = self.encoder(x)[0]
        elif self.encoder_type == "mamba":
            x = self.encoder(x)
        else:
            raise ValueError(f"Invalid encoder_type: {self.encoder_type}")
        return x, time_steps, attn


class EnhancedTimeEmbedding(nn.Module):
    def __init__(self, in_features, n_hidden, d_model, activate="gelu", time_activate="sin", dropout=0.1):
        super(EnhancedTimeEmbedding, self).__init__()
        
        self.time_activate = time_activate
        self.activate = nn.GELU() if activate == "gelu" else nn.ReLU()
        
        # absolute time encoding
        self.abs_encoding = nn.Sequential(
            nn.Linear(in_features, d_model // 2),
            nn.BatchNorm1d(d_model // 2),
            self.activate,
            nn.Dropout(dropout),
        )
        
        # relative time encoding
        self.rel_encoding = nn.Sequential(
            nn.Linear(in_features, d_model // 2),
            nn.BatchNorm1d(d_model // 2),
            self.activate,
            nn.Dropout(dropout),
        )
        
        # periodic encoding
        self.freq_encoding = nn.Sequential(
            nn.Linear(d_model  // 2, d_model // 2),
            nn.BatchNorm1d(d_model // 2),
            self.activate,
            nn.Dropout(dropout),
        )
        
        # mixed encoding
        self.fusion = nn.Sequential(
            nn.Linear(d_model + d_model // 2, d_model),
            nn.BatchNorm1d(d_model),
            self.activate,
            nn.Dropout(dropout),
        )

        # frequency parameter
        self.freq_params = nn.Parameter(torch.randn(d_model // 2) * 0.01) 
        
        # initialize weights
        self._init_weights()
    
    def _init_weights(self):
        # initialize linear layers in abs_encoding
        for m in self.abs_encoding.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0)
        
        # initialize linear layers in rel_encoding
        for m in self.rel_encoding.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0)
        
        # initialize freq_encoding(if exists)
        if hasattr(self, 'freq_encoding'):
            for m in self.freq_encoding.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm1d):
                    nn.init.constant_(m.weight, 1.0)
                    nn.init.constant_(m.bias, 0)
        
        # initialize linear layers in fusion(if exists)
        if hasattr(self, 'fusion'):
            for m in self.fusion.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm1d):
                    nn.init.constant_(m.weight, 1.0)
                    nn.init.constant_(m.bias, 0)
        
        # initialize freq_params(if exists)
        if hasattr(self, 'freq_params'):
            nn.init.normal_(self.freq_params, mean=0.0, std=0.02)
        
    def forward(self, x):
        batch_size, seq_len, feature_dim = x.shape
        
        # absolute time encoding - adjust dimension to fit BatchNorm1d
        x_abs = x.view(-1, feature_dim)  # [B*L, F]
        abs_enc = self.abs_encoding[0](x_abs)  # apply Linear layer
        abs_enc = abs_enc.view(batch_size, seq_len, -1).transpose(1, 2)  # [B, C, L]
        abs_enc = self.abs_encoding[1](abs_enc)  # apply BatchNorm1d
        abs_enc = abs_enc.transpose(1, 2)  # [B, L, C]
        abs_enc = self.abs_encoding[2](abs_enc)  # apply activation function
        abs_enc = self.abs_encoding[3](abs_enc)  # apply Dropout
        
        # relative time encoding - calculate difference between adjacent time points
        if seq_len > 1:
            # calculate time difference
            time_diff = x[:, 1:, :] - x[:, :-1, :]
            # pad the first position
            padding = torch.zeros_like(time_diff[:, :1, :])
            time_diff = torch.cat([padding, time_diff], dim=1)
        else:
            time_diff = torch.zeros_like(x)
        
        # process relative time encoding - adjust dimension to fit BatchNorm1d
        x_rel = time_diff.view(-1, feature_dim)
        rel_enc = self.rel_encoding[0](x_rel)  # apply Linear layer
        rel_enc = rel_enc.view(batch_size, seq_len, -1).transpose(1, 2)  # [B, C, L]
        rel_enc = self.rel_encoding[1](rel_enc)  # apply BatchNorm1d
        rel_enc = rel_enc.transpose(1, 2)  # [B, L, C]
        rel_enc = self.rel_encoding[2](rel_enc)  # apply activation function
        rel_enc = self.rel_encoding[3](rel_enc)  # apply Dropout
        
        # periodic encoding
        if self.time_activate == "sin":
            # use different frequencies of sine function
            x_reshaped = x.view(-1, 1)  # reshape x to [batch_size*seq_len, 1]
            freqs = torch.matmul(x_reshaped, self.freq_params.unsqueeze(0)).view(batch_size, seq_len, -1)
            
            # process frequency encoding - adjust dimension to fit BatchNorm1d
            x_freq = freqs.view(-1, freqs.size(-1))
            freq_enc = self.freq_encoding[0](x_freq)  # apply Linear layer
            freq_enc = freq_enc.view(batch_size, seq_len, -1).transpose(1, 2)  # [B, C, L]
            freq_enc = self.freq_encoding[1](freq_enc)  # apply BatchNorm1d
            freq_enc = freq_enc.transpose(1, 2)  # [B, L, C]
            freq_enc = torch.sin(freq_enc)  # apply sin first then apply activation
            freq_enc = self.freq_encoding[2](freq_enc)  # apply activation function
            freq_enc = self.freq_encoding[3](freq_enc)  # apply Dropout
        else:
            x_freq = x.view(-1, feature_dim)
            freq_enc = self.freq_encoding[0](x_freq)  # apply Linear layer
            freq_enc = freq_enc.view(batch_size, seq_len, -1).transpose(1, 2)  # [B, C, L]
            freq_enc = self.freq_encoding[1](freq_enc)  # apply BatchNorm1d
            freq_enc = freq_enc.transpose(1, 2)  # [B, L, C]
            freq_enc = self.freq_encoding[2](freq_enc)  # apply activation function
            freq_enc = self.freq_encoding[3](freq_enc)  # apply Dropout
        
        # concatenate all encodings
        combined = torch.cat([abs_enc, rel_enc, freq_enc], dim=-1)
        
        # fuse encodings - adjust dimension to fit BatchNorm1d
        combined = combined.view(-1, combined.size(-1))
        output = self.fusion[0](combined)  # apply Linear layer
        output = output.view(batch_size, seq_len, -1).transpose(1, 2)  # [B, C, L]
        output = self.fusion[1](output)  # apply BatchNorm1d
        output = output.transpose(1, 2)  # [B, L, C]
        output = self.fusion[2](output)  # apply activation function
        output = self.fusion[3](output)  # apply Dropout
        
        return output
