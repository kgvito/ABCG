#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Latent SDE 模型的核心实现

该模块实现了基于随机微分方程(SDE)的潜在动力学模型，用于时间序列分类任务。
与确定性的 Neural ODE 不同，Latent SDE 通过引入随机性来建模数据中的不确定性。

论文参考: 'Latent SDE: Latent Stochastic Differential Equations'
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchsde


def create_net(input_size, hidden_size, output_size, n_layers=2, nonlinearity=nn.Tanh):
    """
    创建一个多层感知机网络

    参数:
        input_size: 输入维度
        hidden_size: 隐藏层维度
        output_size: 输出维度
        n_layers: 隐藏层数量
        nonlinearity: 激活函数类型

    返回:
        构建好的神经网络
    """
    layers = []

    # 第一层：输入到隐藏
    layers.append(nn.Linear(input_size, hidden_size))
    layers.append(nonlinearity())

    # 中间隐藏层
    for _ in range(n_layers - 1):
        layers.append(nn.Linear(hidden_size, hidden_size))
        layers.append(nonlinearity())

    # 输出层
    layers.append(nn.Linear(hidden_size, output_size))

    return nn.Sequential(*layers)


def init_weights(module):
    """
    初始化神经网络权重，提高训练稳定性

    参数:
        module: 要初始化的神经网络模块
    """
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight.data)
        if module.bias is not None:
            module.bias.data.fill_(0.0)


class LatentSDE(torchsde.SDEIto):
    """
    潜在随机微分方程模型

    实现了 Ito 随机微分方程：
    dZ_t = f(Z_t, t)dt + g(Z_t, t)dW_t

    其中:
    - Z_t 是隐藏状态
    - f 是漂移函数
    - g 是扩散函数
    - W_t 是布朗运动
    """

    def __init__(
        self, latent_dim, context_dim, hidden_dim=64, n_layers=2, noise_type="diagonal"
    ):
        """
        初始化潜在 SDE 模型

        参数:
            latent_dim: 潜变量维度
            context_dim: 上下文维度，用于后验漂移
            hidden_dim: 隐藏层维度
            n_layers: 网络层数
            noise_type: 噪声类型，'diagonal' 或 'general'
        """
        super(LatentSDE, self).__init__(noise_type=noise_type)

        self.latent_dim = latent_dim
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim

        # 先验漂移函数 (用于生成过程)
        # Prior drift depends on (z, t)
        self.prior_drift = create_net(
            input_size=latent_dim + 1,
            hidden_size=hidden_dim,
            output_size=latent_dim,
            n_layers=n_layers,
        )

        # 后验漂移函数 (用于推断过程，包含上下文信息)
        # Posterior drift depends on (z, t, context)
        self.posterior_drift = create_net(
            input_size=latent_dim + 1 + context_dim,
            hidden_size=hidden_dim,
            output_size=latent_dim,
            n_layers=n_layers,
        )

        # 扩散函数 (噪声幅度)
        if noise_type == "diagonal":
            diffusion_output_size = latent_dim
        else:
            diffusion_output_size = latent_dim * latent_dim

        # Diffusion depends on (z, t)
        self.diffusion = create_net(
            input_size=latent_dim + 1,
            hidden_size=hidden_dim,
            output_size=diffusion_output_size,
            n_layers=n_layers,
        )

        # 初始化所有网络权重
        self.apply(init_weights)

        self.context = None  # 存储当前的上下文信息

    def set_context(self, context):
        """
        设置当前上下文

        参数:
            context: 上下文向量
        """
        self.context = context

    def f(self, t, y):
        """
        后验漂移函数

        参数:
            t: 时间点
            y: 状态

        返回:
            漂移向量
        """
        # 如果有上下文，使用后验漂移
        # 拼接时间标量到输入（广播为 batch 大小）
        t_col = torch.ones(y.size(0), 1, device=y.device, dtype=y.dtype) * t
        if self.context is not None:
            context_expanded = self.context.expand(y.size(0), -1)
            y_context_t = torch.cat([y, t_col, context_expanded], dim=1)
            return self.posterior_drift(y_context_t)
        else:
            y_t = torch.cat([y, t_col], dim=1)
            return self.prior_drift(y_t)

    def g(self, t, y):
        """
        扩散函数

        参数:
            t: 时间点
            y: 状态

        返回:
            扩散矩阵/向量
        """
        # 计算扩散项
        t_col = torch.ones(y.size(0), 1, device=y.device, dtype=y.dtype) * t
        y_t = torch.cat([y, t_col], dim=1)
        diffusion = self.diffusion(y_t)

        # 确保正值（通过 softplus），增加数值稳定性
        diffusion = F.softplus(diffusion)

        return diffusion

    def h(self, t, y):
        """
        先验漂移函数

        参数:
            t: 时间点
            y: 状态

        返回:
            漂移向量
        """
        # 计算先验漂移
        t_col = torch.ones(y.size(0), 1, device=y.device, dtype=y.dtype) * t
        y_t = torch.cat([y, t_col], dim=1)
        return self.prior_drift(y_t)


class _LatentSDE(nn.Module):
    """
    潜在 SDE 分类模型

    基于论文 "Scalable Gradients for Stochastic Differential Equations" (Li et al., 2020)
    实现的标准 Latent SDE 架构，用于时间序列分类任务。

    该模型使用变分自编码器框架，其中：
    - 编码器将观测序列编码为潜在初始状态的分布
    - SDE 在潜在空间中建模动态演化
    - 解码器将潜在状态映射到观测空间或分类结果
    """

    def __init__(
        self,
        n_features,
        n_hidden,
        n_classes,
        interpolation="cubic",
        hidden_hidden_channels=64,
        num_hidden_layers=2,
        static_dim=0,
        class_weight=None,
        dropout=0.1,
        kl_weight=0.1,
        recon_weight=0.01,
        dt=1e-3,
        method="milstein",
        device=torch.device("cpu"),
    ):
        """
        初始化潜在 SDE 分类模型

        参数:
            n_features: 输入特征数
            n_hidden: 隐藏状态维度
            n_classes: 分类类别数
            interpolation: 插值方法（保留兼容性）
            hidden_hidden_channels: 内部网络隐藏层维度
            num_hidden_layers: 内部网络隐藏层数量
            static_dim: 静态特征维度
            class_weight: 类别权重
            device: 设备
        """
        super(_LatentSDE, self).__init__()

        self.n_features = n_features
        self.latent_dim = n_hidden
        self.n_classes = n_classes
        self.interpolation = interpolation
        self.hidden_hidden_channels = hidden_hidden_channels
        self.num_hidden_layers = num_hidden_layers
        self.static_dim = static_dim
        self.class_weight = class_weight
        self.dropout = dropout
        self.kl_weight = kl_weight
        self.recon_weight = recon_weight
        self.dt = dt
        self.method = method
        self.device = device

        # 编码器：改为官方风格的 GRUCell 编码器（输入含 x_t, y_{t-1}, t, t_prev, t_diff）
        class RNNEncoder(nn.Module):
            def __init__(self, rnn_input_dim, hidden_dim):
                super().__init__()
                self.rnn_cell = nn.GRUCell(rnn_input_dim, hidden_dim)

            def forward(self, h, x_current, y_prev, t_current, t_prev):
                t_current = torch.ones(x_current.shape[0], 1, device=x_current.device, dtype=x_current.dtype) * t_current
                t_prev = torch.ones_like(t_current) * t_prev
                t_diff = t_current - t_prev
                inp = torch.cat([x_current, y_prev, t_current, t_prev, t_diff], dim=1)
                return self.rnn_cell(inp, h)

        # 输入 = [x_t(with mask)=2D, y_prev=H, t_current=1, t_prev=1, t_diff=1]
        self.encoder_rnn = RNNEncoder(rnn_input_dim=n_features * 2 + n_hidden + 3, hidden_dim=n_hidden)
        self.z0_head = nn.Linear(n_hidden, n_hidden * 2)

        # 潜在 SDE 模型
        self.latent_sde = LatentSDE(
            latent_dim=n_hidden,
            context_dim=n_hidden,
            hidden_dim=hidden_hidden_channels,
            n_layers=num_hidden_layers,
            noise_type="diagonal",
        )

        # 解码器：将潜在状态映射回观测空间（用于重构损失）
        from ..latentode.core import create_net

        self.decoder = create_net(
            n_inputs=n_hidden,
            n_outputs=n_features,
            n_layers=2,
            n_units=hidden_hidden_channels,
            nonlinear=nn.ReLU,
        )

        # 分类器：将潜在状态映射到分类结果
        classifier_input_dim = n_hidden
        if static_dim > 0:
            classifier_input_dim += static_dim

        # 增强分类器的正则化能力
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, hidden_hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_hidden_channels, n_classes),
        )

        # 先验分布 p(z_0) = N(0, I)
        from torch.distributions import Normal

        self.z0_prior = Normal(
            torch.zeros(n_hidden).to(device), torch.ones(n_hidden).to(device)
        )

    def reparameterize(self, mean, logvar):
        """
        重参数化技巧
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def kl_divergence(self, mean, logvar):
        """
        计算 KL 散度 KL(q(z0|x) || p(z0))
        """
        return -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=-1)

    def forward(self, inputs: dict, training: bool = True) -> dict:
        """
        Latent SDE 前向传播

        实现变分自编码器的完整推理和训练流程，与 Latent ODE 保持一致的数据格式：
        1. 编码：从观测序列推断潜在初始状态分布
        2. 采样：从后验分布采样潜在状态
        3. 动态建模：使用 SDE 在潜在空间建模时间演化
        4. 解码：将潜在状态解码为观测和分类结果
        5. 损失计算：重构损失 + KL 散度 + 分类损失

        参数:
            inputs: 输入数据字典，按照原始 Latent ODE 格式：
                - observed_data: (T, N, D) 观测数据
                - observed_tp: (T,) 观测时间点
                - observed_mask: (T, N, D) 观测掩码
                - labels: (N,) 标签
                - static: (N, static_dim) 静态特征（可选）
            training: 是否为训练模式

        返回:
            包含预测结果和损失的字典
        """
        # 提取输入数据
        data_dict = inputs

        # 获取观测数据、时间步和掩码 - 按照原始 Latent ODE 格式
        observed_data = data_dict["observed_data"]  # (T, N, D)
        observed_tp = data_dict["observed_tp"]  # (T,)
        observed_mask = data_dict.get("observed_mask", None)  # (T, N, D)

        if observed_mask is None:
            observed_mask = torch.ones_like(observed_data)

        # 转换数据格式：从 (T, N, D) 转换为 (N, T, D) 以兼容编码器
        observed_data = observed_data.permute(1, 0, 2)  # (N, T, D)
        observed_mask = observed_mask.permute(1, 0, 2)  # (N, T, D)

        batch_size = observed_data.size(0)

        # 将观测数据和掩码拼接
        xm = torch.cat((observed_data, observed_mask), dim=-1)  # (N,T,D*2)
        batch_size, n_tp, _ = xm.size()
        # 初始化隐状态与上一时刻 y_prev（可用 0 向量）
        h = torch.zeros(batch_size, self.latent_dim, device=self.device)
        y_prev = torch.zeros(batch_size, self.latent_dim, device=self.device)
        for i in range(n_tp):
            x_current = xm[:, i, :]
            t_curr = observed_tp[i]
            t_prev = observed_tp[i - 1] if i > 0 else observed_tp[0]
            h = self.encoder_rnn(h, x_current, y_prev, t_curr, t_prev)
            y_prev = h

        # 获取最终的潜在初始状态分布
        mu_logstd = self.z0_head(h)
        first_point_mu, first_point_std = torch.chunk(mu_logstd, 2, dim=-1)

        # 确保标准差为正值
        first_point_std = first_point_std.abs()
        # 从后验分布采样潜在初始状态
        # 使用重参数化技巧进行采样
        eps = torch.randn_like(first_point_std)
        first_point_enc = first_point_mu + first_point_std * eps

        # 设置 SDE 的上下文（使用编码器的输出作为上下文）
        context = first_point_mu  # 使用均值作为上下文
        self.latent_sde.set_context(context)

        # 使用严格等距时间网格 [0,1]，避免非严格单调的时间轴导致报错
        n_tp = observed_data.size(1)
        t = torch.linspace(0.0, 1.0, n_tp, device=observed_data.device, dtype=torch.float32)

        # 积分潜在 SDE - 根据训练/测试模式使用不同策略
        z_sample = torchsde.sdeint(
            sde=self.latent_sde,
            y0=first_point_enc,
            ts=t,
            method=self.method,
            dt=self.dt,
            adaptive=False,
            # 用显式 BrownianInterval 更贴近官方实现
            bm=torchsde.BrownianInterval(t0=t[0].item(), t1=t[-1].item(), size=first_point_enc.size(), device=first_point_enc.device),
        )

        latent_repr = z_sample[-1]  # 使用SDE积分的最终状态

        # 处理静态特征
        if self.static_dim > 0:
            if "static" in data_dict and data_dict["static"] is not None:
                # 如果数据中包含静态特征，直接使用
                static_features = data_dict["static"]
                latent_repr = torch.cat([latent_repr, static_features], dim=1)
            else:
                # 如果配置了static_dim但数据中没有静态特征，创建零填充
                from pyists.utils.logging import logger

                logger.warning(
                    f"配置了static_dim={self.static_dim}但数据中没有静态特征，使用零填充"
                )
                batch_size = latent_repr.shape[0]
                zero_static = torch.zeros(
                    batch_size,
                    self.static_dim,
                    device=latent_repr.device,
                    dtype=latent_repr.dtype,
                )
                latent_repr = torch.cat([latent_repr, zero_static], dim=1)

        # 分类预测
        classification_pred = self.classifier(latent_repr)

        # 使用 SDE 积分的结果进行解码
        # 全时序或末时刻重构
        z_T = z_sample[-1]  # 终止状态 (N, H)
        if getattr(self, "full_seq_recon", False):
            # z_sample: (T, N, H) -> 解码为 (T, N, D)
            pred_x = self.decoder(z_sample)
        else:
            pred_x = self.decoder(z_T.unsqueeze(0))

        # 准备返回结果
        return_results = {
            "classification_pred": classification_pred,
            "pred_x": pred_x,
            "kl_first_p": None,  # 将在下面计算
            "std_first_p": torch.mean(first_point_std) if training else None,
        }

        # 高斯对数似然（与官方一致），按观测掩码加权
        def log_normal_pdf(x, mean, logvar, mask):
            const = torch.log(torch.tensor(2.0 * 3.141592653589793, device=x.device, dtype=x.dtype))
            return -0.5 * (const + logvar + (x - mean) ** 2.0 / torch.exp(logvar)) * mask

        obsrv_std = torch.tensor(0.01, device=observed_data.device, dtype=observed_data.dtype)
        if getattr(self, "full_seq_recon", False):
            pred_x_align = pred_x.permute(1, 0, 2)  # (B,T,D)
            min_len = min(pred_x_align.size(1), observed_data.size(1))
            noise_logvar = (2.0 * torch.log(obsrv_std)).expand_as(pred_x_align[:, :min_len, :])
            pdf = log_normal_pdf(observed_data[:, :min_len, :], pred_x_align[:, :min_len, :], noise_logvar, observed_mask[:, :min_len, :])
            recon_nll = -pdf.sum() / observed_mask[:, :min_len, :].sum().clamp_min(1.0)
        else:
            target = observed_data[:, -1, :]
            mask_last = observed_mask[:, -1, :]
            logits = pred_x.squeeze(0)
            noise_logvar = (2.0 * torch.log(obsrv_std)).expand_as(logits)
            pdf = log_normal_pdf(target, logits, noise_logvar, mask_last)
            recon_nll = -pdf.sum() / mask_last.sum().clamp_min(1.0)

        if training:
            labels = data_dict.get("labels", None)
            classification_loss = None
            if labels is not None:
                # 确保标签是 1D
                if len(labels.shape) > 1:
                    labels = labels.squeeze()
                return_results["label"] = labels
                if self.class_weight is not None:
                    criterion = nn.CrossEntropyLoss(weight=self.class_weight)
                else:
                    criterion = nn.CrossEntropyLoss()
                classification_loss = criterion(classification_pred, labels)

            # KL 散度损失（变分下界的正则化项）
            from torch.distributions import Normal, kl_divergence

            first_point_std_abs = torch.abs(first_point_std)
            fp_distr = Normal(first_point_mu, first_point_std_abs)
            kldiv_z0 = kl_divergence(fp_distr, self.z0_prior)

            if len(kldiv_z0.size()) > 1:
                kldiv_z0 = torch.mean(kldiv_z0, -1)
            kl0 = torch.mean(kldiv_z0)

            # 近似路径KL: 0.5 * ∫ ||(f_post-f_prior)/g||^2 dt（离散近似）
            try:
                # 计算每一步的 u_t
                u_sq_sum = []
                for k in range(1, t.numel()):
                    tk = t[k]
                    zk = z_sample[k]
                    # u = (f_post - f_prior) / g
                    f_post = self.latent_sde.f(tk, zk)
                    f_prior = self.latent_sde.h(tk, zk)
                    g = self.latent_sde.g(tk, zk)
                    g = torch.clamp(g, min=1e-6)
                    u = (f_post - f_prior) / g
                    dtk = (t[k] - t[k - 1]).abs()
                    u_sq_sum.append(0.5 * (u.pow(2).sum(dim=1).mean()) * dtk)
                kl_path = torch.stack(u_sq_sum).sum() if len(u_sq_sum) > 0 else torch.tensor(0.0, device=t.device)
            except Exception:
                kl_path = torch.tensor(0.0, device=t.device)

            # 汇总总损失：若无标签，仅用 nll+KL
            base_loss = self.recon_weight * recon_nll + self.kl_weight * (kl0 + kl_path)
            total_loss = base_loss if classification_loss is None else (classification_loss + base_loss)

            return_results.update(
                {
                    "loss": total_loss,
                    "classification_loss": classification_loss if classification_loss is not None else torch.tensor(0.0, device=observed_data.device),
                    "nll": recon_nll,
                    "kl_loss": kl0 + kl_path,
                    "kl_first_p": kl0,
                    "kl_path": kl_path,
                }
            )

        return return_results
