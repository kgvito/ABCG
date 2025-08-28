"""

"""
import torch
from torch import nn
import torch.nn.functional as F
import torch.nn.utils.spectral_norm as spectral_norm

from pyists.net.modules.abcg.embedding import DataEmbedding, TimeEmbedding
from pyists.net.modules.abcg.fusion_layer import CNN2Former, Former2CNN
from pyists.net.modules.abcg.global_layer import IrregularTimeEncoderLayer, IrregularTimeAttentionLayer
from pyists.net.modules.abcg.local_layer import ConvModule, MeasurementEncoderLayer
from pyists.net.modules.abcg.mamba.mamba import Mamba, MambaConfig




class EnhancedFeatureFusion(nn.Module):
    def __init__(self, d_model, n_heads=4, dropout=0.1):
        super(EnhancedFeatureFusion, self).__init__()
        # cross attention mechanism
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=n_heads, 
            dropout=dropout,
            batch_first=True
        )
        # adaptive gate mechanism
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        # feature enhancement
        self.feature_enhance = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model)
        )
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x1, x2):
        # x1: first feature [b, L, C]
        # x2: second feature [b, L, C]
        
        # cross attention fusion
        attn_out, _ = self.cross_attn(x1, x2, x2)
        
        # concatenate original features and attention outputs
        concat_feat = torch.cat([x1, attn_out], dim=-1)
        
        # calculate adaptive gate weights
        gate = self.gate_net(concat_feat)
        
        # gated fusion
        fused_feat = gate * x1 + (1 - gate) * attn_out
        
        # feature enhancement
        enhanced_feat = self.feature_enhance(fused_feat)
        
        # residual connection and normalization
        output = self.norm(enhanced_feat + x1)
        
        return output

class CNNEncoder(nn.Module):
    def __init__(
            self,
            n_features,
            d_model,
            activate="gelu",
            conv_layers=None,
            time_feature=True,
    ):
        super(CNNEncoder, self).__init__()
        self.first_conv = ConvModule(n_features - 1 if time_feature else n_features, d_model, activate)
        self.conv_layers = nn.ModuleList(conv_layers)

    def forward(self, x, time_steps, measurement, attn_mask=None, time_mask=None):
        measurement = self.first_conv(measurement).permute(0, 2, 1)  # [b,24,256]

        for conv_layer in self.conv_layers:
            measurement = conv_layer(measurement)  # [b, C, L]

        x = measurement.permute(0, 2, 1)  # [b, L, C]

        return x, None


class ITSAEncoder(nn.Module):
    def __init__(
            self,
            n_features,
            d_model,
            activate="gelu",
            attention_layers=None,
    ):
        super(ITSAEncoder, self).__init__()
        self.first_conv = ConvModule(n_features, d_model, activate)
        self.attn_layers = nn.ModuleList(attention_layers)

    def forward(self, x, time_steps, measurement, attn_mask=None, time_mask=None):
        attns = []

        for attn_layer in self.attn_layers:
            x, time_steps, attn = attn_layer(x, time_steps, attn_mask=attn_mask)  # [b, L, C]
            attns.append(attn)

        return x, attns


class Encoder(nn.Module):
    def __init__(
            self,
            n_features,
            d_model,
            activate="gelu",
            attention_layers=None,
            conv_layers=None,
            cnn2former_layers=None,
            former2cnn_layers=None,
            is_ca=True,
            is_gated=True,
            time_feature=True,
            encoder_type="gru",
    ):
        super(Encoder, self).__init__()
        self.first_conv = ConvModule(n_features - 1 if time_feature else n_features, d_model, activate)
        self.attn_layers = nn.ModuleList(attention_layers)
        self.conv_layers = nn.ModuleList(conv_layers)
        self.cnn2former_layers = nn.ModuleList(cnn2former_layers)
        self.former2cnn_layers = nn.ModuleList(former2cnn_layers)
        self.norm = nn.LayerNorm(d_model)
        self.pre_norm = nn.LayerNorm(d_model)  # add pre-normalization layer

        self.is_ca = is_ca
        self.is_gated = is_gated
        # add residual projection layer, handle dimension mismatch
        self.res_proj = nn.Linear(d_model, d_model)
        self.n_layers = len(attention_layers) if attention_layers is not None else 0
        self.norm = nn.BatchNorm1d(d_model)
        self.encoder_type = encoder_type
        if self.encoder_type == "gru":
            self.encoder = nn.GRU(input_size=d_model * 2, hidden_size=d_model * 2, num_layers=1, batch_first=True)
        elif encoder_type == "mamba":
            self.encoder = Mamba(
                MambaConfig(d_model=d_model * 2, n_layers=1)
            )
        else:
            raise ValueError(f"Invalid encoder_type: {encoder_type}")

    def forward(self, x, time_steps, measurement, attn_mask=None, time_mask=None):
        # print(x.shape, time_steps.shape, measurement.shape)
        attns = []
        measurement = self.first_conv(measurement).permute(0, 2, 1)  # [b,24,256]
        # x_res = x  # save initial input for global residual connection

        for i, (attn_layer, conv_layer, cnn2former_layer, former2cnn_layer) in enumerate(zip(
                self.attn_layers, self.conv_layers, self.cnn2former_layers, self.former2cnn_layers)):
            
            if self.is_ca:
                x_temp, _ = cnn2former_layer(x, measurement, measurement)  # [b, L, C]
                measurement = conv_layer(measurement)  # [b, C, L]
                x, time_steps, attn = attn_layer(x_temp, time_steps, attn_mask=attn_mask)  # [b, L, C]
                measurement, _ = former2cnn_layer(measurement, x, x)  # [b, C, L]
                attns.append(attn)
            else:
                measurement = conv_layer(measurement)  # [b, C, L]
                x, time_steps, attn = attn_layer(x, time_steps, attn_mask=attn_mask)  # [b, L, C]
                
                if self.is_gated:
                    x = self.norm(self.gate1(x) + self.gate2(measurement.permute(0, 2, 1)))  # [b, L, C]
                else:
                    x = x + measurement.permute(0, 2, 1)  # [b, L, C]
                
                attns.append(attn)

        x = torch.cat([x, measurement], dim=2)
        # x = x + measurement
        if self.encoder_type == "gru":
            x = self.encoder(x)[0]
        elif self.encoder_type == "mamba":
            x = self.encoder(x)
        else:
            raise ValueError(f"Invalid encoder_type: {self.encoder_type}")
        # x = x[:, -1 ,:]
        return x,  attns


class ABCG(nn.Module):
    def __init__(
            self,
            n_features,
            n_steps,
            d_model,
            n_hidden,
            n_layers,
            n_heads,
            kernel_size,
            stride,
            groups,
            bias,
            activate,
            dropout,
            mamba_layers=2,
            is_ca=True,
            is_gated=True,
            time_activate="sin",
            cnn_type="cbam_multi",
            fusion_type='ISTA+CNN',
            device='cuda',
            time_feature=True,
            encoder_type="gru",
            gate_type="attention",
            t_embedding_type="enhanced",
    ):
        super(ABCG, self).__init__()

        self.device = device
        self.n_heads = n_heads
        self.time_feature = time_feature
        if time_feature:
            n_features += 1

        
        self.dropout = nn.Dropout(dropout)

        self.delta_fc = nn.Linear(n_features, d_model)

        # Embedding
        self.enc_embedding = DataEmbedding(n_features, d_model, dropout=0.)

        if fusion_type == 'ISTA+CNN':
            self.encoder = Encoder(
                n_features=n_features,
                d_model=d_model,
                activate=activate,
                attention_layers=[
                    IrregularTimeEncoderLayer(
                        n_features=n_features,
                        n_hidden=n_hidden,
                        d_model=d_model,
                        activate=activate,
                        attention=IrregularTimeAttentionLayer(d_model, n_hidden, n_heads, dropout, activate=activate),
                        rnn_layers=mamba_layers,
                        encoder_type=encoder_type,
                        t_embedding_type=t_embedding_type,
                    ).to(device) for i in range(n_layers)
                ],
                conv_layers=[MeasurementEncoderLayer(
                    d_model,
                    n_hidden,
                    kernel_size=kernel_size,
                    activate=activate,
                    stride=stride,
                    groups=groups,
                    bias=bias,
                    dropout=dropout,
                    cnn_type=cnn_type).to(device) for _ in range(n_layers)],
                cnn2former_layers=[CNN2Former(
                    n_steps=n_steps,
                    d_model=d_model,
                    n_heads=n_heads,
                    dropout=dropout,
                    gate_type=gate_type,
                    activate=activate
                ).to(device) for _ in range(n_layers)],
                former2cnn_layers=[Former2CNN(
                    n_steps=n_steps,
                    d_model=d_model,
                    n_heads=n_heads,
                    dropout=dropout,
                    gate_type=gate_type,
                    activate=activate
                ).to(device) for _ in range(n_layers)],
                is_ca=is_ca,
                is_gated=is_gated,
                time_feature=time_feature,
                encoder_type=encoder_type,
            ).to(device)
        elif fusion_type == 'CNN':
            self.encoder = CNNEncoder(
                n_features=n_features,
                d_model=d_model,
                activate=activate,
                conv_layers=[MeasurementEncoderLayer(d_model=d_model,
                                                     n_hidden=n_hidden,
                                                     kernel_size=kernel_size,
                                                     activate=activate,
                                                     stride=stride,
                                                     groups=groups,
                                                     bias=bias,
                                                     dropout=dropout,
                                                     cnn_type=cnn_type
                                                     ).to(device) for _ in range(n_layers)],
                time_feature=time_feature,
                ).to(device)
        elif fusion_type == 'ISTA':
            self.encoder = ITSAEncoder(
                n_features=n_features,
                d_model=d_model,
                activate=activate,
                attention_layers=[
                    IrregularTimeEncoderLayer(
                        n_features=n_features,
                        n_hidden=n_hidden,
                        d_model=d_model,
                        activate=activate,
                        attention=IrregularTimeAttentionLayer(d_model, n_hidden, n_heads, dropout, activate=activate),
                        rnn_layers=mamba_layers,
                        encoder_type=encoder_type,
                        t_embedding_type=t_embedding_type,
                    ).to(device)
                    for i in range(n_layers)
                ]).to(device)
        else:
            assert False, 'Invalid fusion type'

        self.time_encoder = TimeEmbedding(in_features=1,
                                          n_hidden=n_hidden,
                                          d_model=d_model,
                                          activate=activate,
                                          time_activate=time_activate
                                          ).to(device)
        
    
    def forward(self, x, time_steps, fit_x, attn_mask=None, time_mask=None):
        if self.time_feature:
            x = torch.cat([x, time_steps], dim=2)  # [b, L, C+1]

        x_normal = self.enc_embedding(x)
        fit_x = fit_x.permute(0, 2, 1)
        x, attns = self.encoder(x_normal, time_steps, fit_x, attn_mask=attn_mask, time_mask=time_mask)
        
        # apply dropout
        x = self.dropout(x)
        
        return x, attns




