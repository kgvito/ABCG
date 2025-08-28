"""

"""

# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :core.py

import torch
import torch.nn as nn
import torchdiffeq
from torch.distributions.normal import Normal
from torch.distributions import kl_divergence


def create_net(n_inputs, n_outputs, n_layers=1, n_units=100, nonlinear=nn.Tanh):
    """Create a simple feedforward network"""
    layers = []
    layers.append(nn.Linear(n_inputs, n_units))
    layers.append(nonlinear())

    for i in range(n_layers - 1):
        layers.append(nn.Linear(n_units, n_units))
        layers.append(nonlinear())

    layers.append(nn.Linear(n_units, n_outputs))
    return nn.Sequential(*layers)


def init_network_weights(net, std=0.1):
    """Initialize network weights"""
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0, std=std)
            nn.init.constant_(m.bias, val=0)


def split_last_dim(data):
    """Split the last dimension of data into two equal parts"""
    last_dim = data.size()[-1]
    last_dim = last_dim // 2

    if len(data.size()) == 3:
        res = data[:, :, :last_dim], data[:, :, last_dim:]
    elif len(data.size()) == 2:
        res = data[:, :last_dim], data[:, last_dim:]
    return res


def sample_standard_gaussian(mu, sigma):
    """Sample from standard gaussian"""
    device = mu.device
    d = torch.distributions.normal.Normal(
        torch.Tensor([0.0]).to(device), torch.Tensor([1.0]).to(device)
    )
    r = d.sample(mu.size()).squeeze(-1)
    return r * sigma.float() + mu.float()


class ODEFunc(nn.Module):
    """ODE function for latent dynamics"""

    def __init__(self, input_dim, latent_dim, ode_func_net, device=torch.device("cpu")):
        super(ODEFunc, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.device = device
        self.gradient_net = ode_func_net

    def forward(self, t, y):
        """Compute dy/dt"""
        grad = self.gradient_net(y)
        return grad


class DiffeqSolver(nn.Module):
    """ODE solver wrapper with optional fixed step size.

    For fixed-step methods like 'euler'/'rk4'/'midpoint', if step_size is not provided,
    it will be inferred from the minimum positive time gap in the given time grid.
    """

    def __init__(
        self,
        ode_func,
        method,
        latents,
        odeint_rtol=1e-4,
        odeint_atol=1e-5,
        device=torch.device("cpu"),
        step_size: float | None = None,
    ):
        super(DiffeqSolver, self).__init__()
        self.ode_method = method
        self.latents = latents
        self.device = device
        self.ode_func = ode_func
        self.odeint_rtol = odeint_rtol
        self.odeint_atol = odeint_atol
        self.step_size = step_size

    def forward(self, first_point, time_steps_to_predict, backwards=False):
        """Decode the trajectory through ODE Solver"""
        n_traj_samples, n_traj = first_point.size()[0], first_point.size()[1]

        # Prepare options for fixed-step methods
        options = None
        fixed_methods = {"euler", "rk4", "midpoint"}
        if self.ode_method in fixed_methods:
            step = self.step_size
            if step is None:
                # infer a safe step size from provided time grid
                if time_steps_to_predict.numel() > 1:
                    dt = torch.diff(time_steps_to_predict)
                    # take minimal positive |dt|
                    step_val = dt.abs().min().item()
                    # fallback if degenerate
                    if not (step_val > 0):
                        step_val = 1.0
                else:
                    step_val = 1.0
                step = float(step_val)
            options = {"step_size": step}

        # 若时间点过长或方法为 euler/rk4/midpoint，则显式下发较大的步长，避免过多步积分导致极慢
        if self.ode_method in {"euler", "rk4", "midpoint"}:
            step = self.step_size
            if step is None:
                if time_steps_to_predict.numel() > 1:
                    dt = torch.diff(time_steps_to_predict)
                    step_val = max(dt.abs().min().item(), 1e-2)
                else:
                    step_val = 1.0
                step = float(step_val)
            options = {"step_size": step}
        else:
            options = None

        pred_y = torchdiffeq.odeint(
            self.ode_func,
            first_point,
            time_steps_to_predict,
            rtol=self.odeint_rtol,
            atol=self.odeint_atol,
            method=self.ode_method,
            options=options,
        )
        pred_y = pred_y.permute(1, 2, 0, 3)

        assert pred_y.size()[0] == n_traj_samples
        assert pred_y.size()[1] == n_traj

        return pred_y

    def euler_step(self, y, dt):
        """Fast single-step Euler update for ODE-RNN when method=='euler'.

        Parameters
        ----------
        y : Tensor, shape [batch, latent_dim]
            Current latent state.
        dt : Tensor or float
            Time increment for the step.
        """
        # ensure dt is a scalar tensor on the right device/dtype
        if not torch.is_tensor(dt):
            dt = torch.tensor(dt, device=y.device, dtype=y.dtype)
        else:
            dt = dt.to(device=y.device, dtype=y.dtype)
        # ODEFunc expects (t, y); t is unused in our implementation
        dy = self.ode_func(None, y)
        return y + dy * dt


class GRU_unit(nn.Module):
    """GRU unit for encoder"""

    def __init__(self, latent_dim, input_dim, n_units=100, device=torch.device("cpu")):
        super(GRU_unit, self).__init__()

        self.update_gate = nn.Sequential(
            nn.Linear(latent_dim * 2 + input_dim, n_units),
            nn.Tanh(),
            nn.Linear(n_units, latent_dim),
            nn.Sigmoid(),
        )
        init_network_weights(self.update_gate)

        self.reset_gate = nn.Sequential(
            nn.Linear(latent_dim * 2 + input_dim, n_units),
            nn.Tanh(),
            nn.Linear(n_units, latent_dim),
            nn.Sigmoid(),
        )
        init_network_weights(self.reset_gate)

        self.new_state_net = nn.Sequential(
            nn.Linear(latent_dim * 2 + input_dim, n_units),
            nn.Tanh(),
            nn.Linear(n_units, latent_dim * 2),
        )
        init_network_weights(self.new_state_net)

    def forward(self, y_mean, y_std, x, masked_update=True):
        y_concat = torch.cat([y_mean, y_std, x], -1)

        update_gate = self.update_gate(y_concat)
        reset_gate = self.reset_gate(y_concat)
        concat = torch.cat([y_mean * reset_gate, y_std * reset_gate, x], -1)

        new_state, new_state_std = split_last_dim(self.new_state_net(concat))
        new_state_std = new_state_std.abs()

        new_y = (1 - update_gate) * new_state + update_gate * y_mean
        new_y_std = (1 - update_gate) * new_state_std + update_gate * y_std

        if masked_update:
            # Update only if at least one feature is present
            n_data_dims = x.size(-1) // 2
            if len(x.shape) == 3:
                mask = x[:, :, n_data_dims:]
                mask = (torch.sum(mask, -1, keepdim=True) > 0).float()
            else:  # 2D tensor case
                mask = x[:, n_data_dims:]
                mask = (torch.sum(mask, -1, keepdim=True) > 0).float()

            new_y = mask * new_y + (1 - mask) * y_mean
            new_y_std = mask * new_y_std + (1 - mask) * y_std

        new_y_std = new_y_std.abs()
        return new_y, new_y_std


class Encoder_z0_ODE_RNN(nn.Module):
    """Encoder that uses ODE-RNN to encode initial state"""

    def __init__(
        self,
        latent_dim,
        input_dim,
        z0_diffeq_solver,
        z0_dim,
        n_gru_units=100,
        device=torch.device("cpu"),
    ):
        super(Encoder_z0_ODE_RNN, self).__init__()

        self.latent_dim = latent_dim
        self.input_dim = input_dim
        self.device = device
        self.z0_dim = z0_dim

        self.z0_diffeq_solver = z0_diffeq_solver
        self.gru_rnn = GRU_unit(
            latent_dim, input_dim, n_units=n_gru_units, device=device
        )
        self.z0_net = nn.Linear(latent_dim, z0_dim * 2)
        init_network_weights(self.z0_net)

    def forward(self, data, time_steps, run_backwards=True):
        # data shape: [batch_size, n_tp, n_dims]
        # time_steps shape: [n_tp]

        batch_size, n_tp, n_dims = data.size()

        # Initialize hidden state
        h = torch.zeros(batch_size, self.latent_dim).to(self.device)
        h_std = torch.zeros(batch_size, self.latent_dim).to(self.device)

        # Process time steps
        if run_backwards:
            time_points = torch.flip(time_steps, [0])
            data = torch.flip(data, [1])
        else:
            time_points = time_steps

        for i in range(n_tp):
            if i > 0:
                # Solve ODE between time points
                dt = time_points[i] - time_points[i - 1]
                if (
                    hasattr(self, "z0_diffeq_solver")
                    and self.z0_diffeq_solver is not None
                    and getattr(self.z0_diffeq_solver, "ode_method", None) == "euler"
                ):
                    # Fast path: one Euler step without calling odeint
                    h = self.z0_diffeq_solver.euler_step(h, dt)
                else:
                    time_interval = torch.stack(
                        [torch.tensor(0.0, device=self.device, dtype=dt.dtype), dt]
                    )
                    h_ode = self.z0_diffeq_solver(h.unsqueeze(0), time_interval)
                    h = h_ode[0, :, -1, :]

            # Update with observation
            # Concatenate data and mask for GRU input
            obs_data = data[:, i, : n_dims // 2]  # actual observations
            obs_mask = data[:, i, n_dims // 2 :]  # mask
            gru_input = torch.cat([obs_data, obs_mask], dim=-1)  # (batch, 2*n_features)
            h, h_std = self.gru_rnn(h, h_std, gru_input)

        # Get final z0
        z0_mean, z0_std = split_last_dim(self.z0_net(h))
        z0_std = z0_std.abs()

        return z0_mean, z0_std


class Decoder(nn.Module):
    """Decoder that maps from latent space to observation space"""

    def __init__(self, latent_dim, input_dim):
        super(Decoder, self).__init__()
        self.latent_dim = latent_dim
        self.input_dim = input_dim

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.Tanh(),
            nn.Linear(latent_dim, input_dim),
        )
        init_network_weights(self.decoder)

    def forward(self, data):
        return self.decoder(data)


class _LatentODE(nn.Module):
    """
    Latent ODE 分类模型

    基于论文 "Latent ODEs for Irregularly-Sampled Time Series" (Rubanova et al., 2019)
    实现的标准 Latent ODE 架构，用于时间序列分类任务。

    该模型使用变分自编码器框架：
    - ODE-RNN 编码器将不规则采样的观测序列编码为潜在初始状态的分布
    - ODE 在潜在空间中建模连续时间动态
    - 解码器将潜在状态映射到观测空间或分类结果
    """

    def __init__(
        self,
        n_features: int,
        n_hidden: int,
        n_classes: int,
        n_steps: int = None,
        dropout: float = 0.0,
        solver: str = "dopri5",
        class_weight=None,
        rec_dims: int = 20,
        gen_layers: int = 1,
        rec_layers: int = 1,
        units: int = 100,
        gru_units: int = 100,
        static_dim: int = 0,
        device: torch.device = torch.device("cuda"),
        # 新增超参数
        odeint_rtol: float = 1e-2,
        odeint_atol: float = 1e-3,
        mse_weight: float = 0.01,
        kl_weight: float = 0.001,
        # 兼容性参数
        interpolation: str = "linear",
        hidden_hidden_channels: int = None,
        num_hidden_layers: int = None,
    ):
        """
        初始化 Latent ODE 分类模型

        参数:
            n_features: 输入特征数
            n_hidden: 隐藏状态维度（潜在空间维度）
            n_classes: 分类类别数
            n_steps: 时间步数（保留兼容性）
            dropout: Dropout 概率
            solver: ODE 求解器方法
            class_weight: 类别权重
            rec_dims: 识别模型（编码器）的潜在维度
            gen_layers: 生成模型 ODE 函数的层数
            rec_layers: 识别模型 ODE 函数的层数
            units: ODE 函数网络的隐藏单元数
            gru_units: GRU 单元数
            static_dim: 静态特征维度
            device: 计算设备
            odeint_rtol: ODE求解器的相对容差
            odeint_atol: ODE求解器的绝对容差
            mse_weight: 重构损失权重
            kl_weight: KL散度损失权重
            interpolation: 插值方法（保留兼容性）
            hidden_hidden_channels: 内部网络隐藏层维度（兼容性参数）
            num_hidden_layers: 内部网络隐藏层数量（兼容性参数）
        """
        super().__init__()
        self.n_features = n_features
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.n_steps = n_steps
        self.solver = solver
        self.class_weight = class_weight
        self.rec_dims = rec_dims
        self.latent_dim = n_hidden
        self.static_dim = static_dim
        self.device = device
        # 保存损失权重
        self.mse_weight = mse_weight
        self.kl_weight = kl_weight

        # 处理兼容性参数
        if hidden_hidden_channels is not None:
            units = hidden_hidden_channels
        if num_hidden_layers is not None:
            gen_layers = rec_layers = num_hidden_layers

        # 输入维度包括数据和掩码
        enc_input_dim = n_features * 2

        # 创建生成模型的 ODE 函数（先验动态）
        ode_func_net = create_net(
            n_hidden, n_hidden, n_layers=gen_layers, n_units=units, nonlinear=nn.Tanh
        )
        self.gen_ode_func = ODEFunc(
            input_dim=n_features,
            latent_dim=n_hidden,
            ode_func_net=ode_func_net,
            device=device,
        )

        # 创建识别模型的 ODE 函数（后验动态）
        rec_ode_func_net = create_net(
            rec_dims, rec_dims, n_layers=rec_layers, n_units=units, nonlinear=nn.Tanh
        )
        self.rec_ode_func = ODEFunc(
            input_dim=enc_input_dim,
            latent_dim=rec_dims,
            ode_func_net=rec_ode_func_net,
            device=device,
        )

        # 创建微分方程求解器 - 使用传入的容差参数
        self.z0_diffeq_solver = DiffeqSolver(
            self.rec_ode_func,
            "euler",
            n_hidden,
            odeint_rtol=odeint_rtol,
            odeint_atol=odeint_atol,
            device=device,
        )

        # 对于生成模型，使用传入的容差参数
        self.diffeq_solver = DiffeqSolver(
            self.gen_ode_func,
            solver,
            n_hidden,
            odeint_rtol=odeint_rtol,
            odeint_atol=odeint_atol,
            device=device,
        )

        # 创建 ODE-RNN 编码器
        self.encoder_z0 = Encoder_z0_ODE_RNN(
            rec_dims,
            enc_input_dim,
            self.z0_diffeq_solver,
            z0_dim=n_hidden,
            n_gru_units=gru_units,
            device=device,
        )

        # 创建观测解码器
        self.decoder = Decoder(n_hidden, n_features)

        # 创建分类解码器
        classifier_input_dim = n_hidden
        if static_dim > 0:
            self.static_encoder = nn.Linear(static_dim, n_hidden)
            classifier_input_dim += n_hidden
        else:
            self.static_encoder = None

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(units, n_classes),
        )

        # 先验分布 p(z_0) = N(0, I)
        self.z0_prior = Normal(
            torch.zeros(n_hidden).to(device), torch.ones(n_hidden).to(device)
        )

    def get_reconstruction(
        self,
        time_steps_to_predict,
        truth,
        truth_time_steps,
        mask=None,
        n_traj_samples=1,
        run_backwards=True,
        training=True,
    ):
        """
        通过变分自编码器框架获取重构结果

        这是 Latent ODE 的核心推理过程：
        1. 使用 ODE-RNN 编码器从观测序列推断潜在初始状态的后验分布 q(z_0|x_{1:T})
        2. 从后验分布采样潜在初始状态
        3. 使用 ODE 求解器在潜在空间中前向积分
        4. 解码潜在轨迹到观测空间

        参数:
            time_steps_to_predict: 预测的时间点
            truth: 真实观测数据
            truth_time_steps: 观测时间点
            mask: 观测掩码
            n_traj_samples: 轨迹采样数量
            run_backwards: 是否反向运行编码器
            training: 是否为训练模式，影响计算精度
        """
        # 将观测数据和掩码拼接作为编码器输入
        if mask is not None:
            truth_w_mask = torch.cat((truth, mask), -1)
        else:
            truth_w_mask = torch.cat((truth, torch.ones_like(truth)), -1)

        # 使用 ODE-RNN 编码器推断潜在初始状态的后验分布
        first_point_mu, first_point_std = self.encoder_z0(
            truth_w_mask, truth_time_steps, run_backwards=run_backwards
        )

        # 确保标准差为正值
        first_point_std = first_point_std.abs()

        # 从后验分布采样潜在初始状态
        if training:
            # 训练时进行采样
            means_z0 = first_point_mu.repeat(n_traj_samples, 1, 1)
            sigma_z0 = first_point_std.repeat(n_traj_samples, 1, 1)
            first_point_enc = sample_standard_gaussian(means_z0, sigma_z0)
        else:
            # 推理时使用均值，避免随机性
            first_point_enc = first_point_mu.repeat(n_traj_samples, 1, 1)

        # 使用 ODE 求解器在潜在空间中积分
        sol_y = self.diffeq_solver(first_point_enc, time_steps_to_predict)

        # 解码潜在轨迹到观测空间（仅在需要时计算）
        pred_x = None
        if training:
            pred_x = self.decoder(sol_y)

        all_extra_info = {
            "first_point": (first_point_mu, first_point_std, first_point_enc),
            "latent_traj": sol_y.detach() if not training else sol_y,
        }

        # 计算 KL 散度 KL[q(z_0|x_{1:T}) || p(z_0)]（仅在训练时）
        kl_first_p = None
        if training:
            fp_mu, fp_std, fp_enc = all_extra_info["first_point"]
            fp_distr = Normal(fp_mu, fp_std.abs() + 1e-6)
            kldiv_z0 = kl_divergence(fp_distr, self.z0_prior)

            if len(kldiv_z0.size()) > 1:
                kldiv_z0 = torch.mean(kldiv_z0, -1)
            kl_first_p = torch.mean(kldiv_z0)

        results = {
            "pred_x": pred_x,
            "info": all_extra_info,
            "kl_first_p": kl_first_p,
            "std_first_p": torch.mean(first_point_std) if training else None,
        }

        return results

    def forward(self, inputs: dict, training: bool = True) -> dict:
        """
        Latent ODE 前向传播

        实现变分自编码器的完整推理和训练流程：
        1. 编码：从观测序列推断潜在初始状态分布
        2. 采样：从后验分布采样潜在状态
        3. 动态建模：使用 ODE 在潜在空间建模时间演化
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

        # 变分推理：获取重构结果和潜在表示
        results = self.get_reconstruction(
            time_steps_to_predict=observed_tp,
            truth=observed_data,
            truth_time_steps=observed_tp,
            mask=observed_mask,
            n_traj_samples=1,
            run_backwards=True,
            training=training,
        )

        # 获取用于分类的潜在表示
        # 使用潜在初始状态的均值作为特征表示
        first_point_mu, _, _ = results["info"]["first_point"]
        latent_repr = first_point_mu.squeeze(0)  # 移除轨迹采样维度

        # 如果有静态特征，进行编码并拼接
        if self.static_dim > 0 and "static" in data_dict:
            static_features = data_dict["static"]
            if self.static_encoder is not None:
                static_encoded = self.static_encoder(static_features)
                latent_repr = torch.cat([latent_repr, static_encoded], dim=1)
            else:
                latent_repr = torch.cat([latent_repr, static_features], dim=1)

        # 分类预测
        classification_pred = self.classifier(latent_repr)

        # 准备返回结果
        return_results = {
            "classification_pred": classification_pred,
            "pred_x": results["pred_x"],
            "kl_first_p": results["kl_first_p"],
            "std_first_p": results["std_first_p"],
        }

        # 添加标签以兼容 base.py
        if "labels" in data_dict and data_dict["labels"] is not None:
            labels = data_dict["labels"]
            # 确保标签是 1D
            if len(labels.shape) > 1:
                labels = labels.squeeze()
            return_results["label"] = labels
        else:
            return_results["label"] = None

        # 训练模式下计算损失
        if training and "labels" in data_dict and data_dict["labels"] is not None:
            labels = return_results["label"]  # 使用处理后的标签

            # 分类损失
            if self.class_weight is not None:
                criterion = nn.CrossEntropyLoss(weight=self.class_weight)
            else:
                criterion = nn.CrossEntropyLoss()
            classification_loss = criterion(classification_pred, labels)

            # 重构损失（变分下界的重构项）- 仅在训练时计算
            if results["pred_x"] is not None:
                pred_x = results["pred_x"]
                if len(pred_x.shape) == 4:  # (n_traj_samples, batch, n_tp, n_features)
                    pred_x = pred_x.squeeze(0)  # 移除轨迹采样维度

                # 仅在观测数据点计算损失（按掩码加权归一）
                diff2 = (pred_x - observed_data) ** 2
                mask = observed_mask.to(diff2.dtype)
                mse_loss = (diff2 * mask).sum() / mask.sum().clamp_min(1.0)
            else:
                mse_loss = torch.tensor(0.0, device=observed_data.device)

            # KL 散度损失（变分下界的正则化项）
            kl_loss = (
                results["kl_first_p"]
                if results["kl_first_p"] is not None
                else torch.tensor(0.0, device=observed_data.device)
            )

            # 总损失：分类损失 + 变分下界（重构损失 + KL散度）
            # 使用较小的权重以避免过度正则化
            total_loss = (
                classification_loss
                + self.mse_weight * mse_loss
                + self.kl_weight * kl_loss
            )

            return_results.update(
                {
                    "loss": total_loss,
                    "classification_loss": classification_loss,
                    "mse_loss": mse_loss,
                    "kl_loss": kl_loss,
                }
            )

        return return_results
