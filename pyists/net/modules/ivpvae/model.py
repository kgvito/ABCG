"""

"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal
from torch.distributions import kl_divergence

from . import utils
from .components import Z_to_mu_ReLU, Z_to_std_ReLU
from .utils import build_ivp_solver


def log_normal_pdf(x, mean, logvar, mask):
    const = torch.from_numpy(np.array([2. * np.pi])).float().to(x.device)
    const = torch.log(const)
    return -.5 * (const + logvar + (x - mean) ** 2. / torch.exp(logvar)) * mask


def compute_log_normal_pdf(observed_data, observed_mask, pred_x, obsrv_std, norm):
    obsrv_std = torch.zeros(pred_x.size()).to(
        observed_data.device) + obsrv_std
    noise_logvar = 2. * torch.log(obsrv_std).to(observed_data.device)
    pdf = log_normal_pdf(observed_data, pred_x, noise_logvar, observed_mask)
    logpx = pdf.sum(-1).sum(-1)
    if norm:
        logpx /= observed_mask.sum(-1).sum(-1)

    return logpx


class IVPVAE(nn.Module):
    def __init__(
            self,
            variable_num,
            latent_dim,
            obsrv_std,
            prior_mu,
            prior_std,
            extrap_full,
            combine_methods,
            norm,
            kl_coef,
            ratio_zz,
            hidden_dim,
            hidden_layers,
            ivp_solver,
            odenet,
            activation,
            final_activation,
            ode_solver,
            solver_step,
            atol,
            rtol,
            flow_layers,
            time_net,
            time_hidden_dim,
            embedding_nn=None,
            reconst_mapper=None,
            aggregate_by_obs: bool = False,
            time_conditional_decoder: bool = False,
            time_embed_dim: int = 8,
    ):
        super(IVPVAE, self).__init__()

        self.extrap_full = extrap_full
        self.combine_methods = combine_methods
        self.norm = norm
        self.kl_coef = kl_coef
        self.ratio_zz = ratio_zz
        self.latent_dim = latent_dim
        self.register_buffer('obsrv_std', torch.tensor([obsrv_std]))
        self.register_buffer('mu', torch.tensor([prior_mu]))
        self.register_buffer('std', torch.tensor([prior_std]))
        self.aggregate_by_obs = aggregate_by_obs
        self.time_conditional_decoder = time_conditional_decoder
        self.time_embed_dim = time_embed_dim
        
        # basic models
        if embedding_nn is None:
            self.embedding_nn = nn.Sequential(
                nn.Linear(variable_num * 2, 200),
                nn.ReLU(),
                nn.Linear(200, latent_dim)
            )
            utils.init_network_weights(self.embedding_nn, method='kaiming_uniform_')
        else:
            self.embedding_nn = embedding_nn
            
        self.ivp_solver = build_ivp_solver(hidden_dim,
                                           hidden_layers,
                                           ivp_solver,
                                           odenet,
                                           activation,
                                           final_activation,
                                           ode_solver,
                                           solver_step,
                                           atol,
                                           rtol,
                                           flow_layers,
                                           time_net,
                                           time_hidden_dim,
                                           latent_dim
                                           )
        
        if self.time_conditional_decoder:
            self.time_mlp = nn.Sequential(
                nn.Linear(1, latent_dim),
                nn.Tanh(),
            )
            self.dec_head = nn.Sequential(
                nn.Linear(latent_dim * 2, 200),
                nn.ReLU(),
                nn.Linear(200, variable_num),
            )
            utils.init_network_weights(self.time_mlp, method='kaiming_uniform_')
            utils.init_network_weights(self.dec_head, method='kaiming_uniform_')
            # 若外部传了 reconst_mapper 也不使用，保持向后兼容
            self.reconst_mapper = None
        else:
            if reconst_mapper is None:
                self.reconst_mapper = nn.Sequential(
                    nn.Linear(latent_dim, 200),
                    nn.ReLU(),
                    nn.Linear(200, variable_num)
                )
                utils.init_network_weights(self.reconst_mapper, method='kaiming_uniform_')
            else:
                self.reconst_mapper = reconst_mapper
            
        self.z2mu_mapper = Z_to_mu_ReLU(self.latent_dim)
        self.z2std_mapper = Z_to_std_ReLU(self.latent_dim)

    def forward(self, batch, k_iwae=1):
        results = dict.fromkeys(
            ['likelihood', 'mse', 'forward_time', 'loss'])

        times_in = batch['times_in']
        data_in = batch['data_in']
        mask_in = batch['mask_in']
        if self.extrap_full == True:
            times_out = batch['times_out']
            data_out = batch['data_out']
            mask_out = batch['mask_out']
        else:
            times_out = batch['times_in']
            data_out = batch['data_in']
            mask_out = batch['mask_in']

        utils.check_mask(data_in, mask_in)

        # Encoder
        data_embeded = self.embedding_nn(data_in, mask_in)

        # 稀疏插补场景下，长缺失段会稀释平均，结合时间存在与观测存在来聚合（官方 t>0 基础上再过滤无观测时刻）
        t_exist = times_in.gt(torch.zeros_like(times_in))
        obs_exist = (mask_in.sum(dim=-1) > 0)
        exist = (t_exist & obs_exist).to(data_in.dtype)
        lat_exist = exist.unsqueeze(-1).repeat(1, 1, self.latent_dim)

        back_time_steps = torch.neg(times_in)

        latent = self.ivp_solver(
            data_embeded.unsqueeze(-2),
            back_time_steps.unsqueeze(-1)
        ).squeeze()

        # To see if the variance of latents is becoming small
        lat_den = lat_exist.sum(dim=-2, keepdim=True).clamp_min(1e-6)
        lat_mu = torch.sum(latent * lat_exist, dim=-2, keepdim=True) / lat_den
        lat_variance = torch.sum((latent - lat_mu) ** 2 * lat_exist,
                                 dim=-2, keepdim=True) / lat_den

        z0_mean = self.z2mu_mapper(latent)
        z0_std = self.z2std_mapper(latent) + 1e-8
        z0_mean = z0_mean * lat_exist


        # KL Divergence Loss
        fp_distr = Normal(z0_mean, z0_std)
        kldiv_z0_all = kl_divergence(
            fp_distr, torch.distributions.Normal(self.mu, self.std))
        assert not (torch.isinf(kldiv_z0_all).any() |
                    torch.isnan(kldiv_z0_all).any())
        kld_den = lat_exist.sum((1, 2)).clamp_min(1e-6)
        kldiv_z0 = torch.sum(kldiv_z0_all * lat_exist, (1, 2)) / kld_den

        # Sampling
        z0_mean_iwae = z0_mean.unsqueeze(0).repeat(k_iwae, 1, 1, 1)
        z0_std_iwae = z0_std.unsqueeze(0).repeat(k_iwae, 1, 1, 1)
        initial_state = utils.sample_standard_gaussian(
            z0_mean_iwae, z0_std_iwae)

        # Integrate inference results
        if self.combine_methods == "average":
            lat_exist_k = lat_exist.unsqueeze(0)
            initial_state = torch.sum(
                initial_state * lat_exist_k, dim=-2, keepdim=True) / lat_exist_k.sum(dim=-2, keepdim=True)
        elif self.combine_methods == "kl_weighted":
            # 使用 KL 的倒数作为权重，偏向于更可靠（KL 更小）的时间点
            kl_r = 1.0 / (kldiv_z0_all + 1e-6)
            kl_w = kl_r / torch.sum(kl_r * lat_exist, dim=-2, keepdim=True).clamp_min(1e-6)
            kl_w_k = (kl_w * lat_exist).unsqueeze(0).repeat(k_iwae, 1, 1, 1)
            initial_state = torch.sum(initial_state * kl_w_k, dim=-2, keepdim=True)
        elif self.combine_methods == "time_weighted":
            # 按与最近观测时刻的时间距离加权，距离越近权重越大
            B, T, D = lat_exist.shape
            time_w = torch.zeros((B, T), dtype=times_in.dtype, device=times_in.device)
            obs_mask_time = (mask_in.sum(dim=-1) > 0) & (times_in > 0)
            eps = torch.tensor(1e-6, dtype=times_in.dtype, device=times_in.device)
            for b in range(B):
                obs_idx = torch.nonzero(obs_mask_time[b], as_tuple=False).squeeze(-1)
                if obs_idx.numel() == 0:
                    # 若该样本无观测，则退回均匀平均
                    time_w[b].fill_(1.0)
                    continue
                t_obs = times_in[b, obs_idx]
                # 对每个 t，取与最近观测时刻的距离
                t_all = times_in[b]
                # 扩展计算 |t_all[:,None] - t_obs[None,:]|
                dist = (t_all.unsqueeze(1) - t_obs.unsqueeze(0)).abs()
                min_dist, _ = dist.min(dim=1)
                time_w[b] = 1.0 / (min_dist + eps)
            # 归一化并与存在掩码相乘
            time_w = time_w / (time_w.sum(dim=-1, keepdim=True) + 1e-6)
            time_w = time_w.unsqueeze(-1).expand(-1, -1, D) * lat_exist
            time_w_k = time_w.unsqueeze(0).repeat(k_iwae, 1, 1, 1)
            denom = time_w_k.sum(dim=-2, keepdim=True).clamp_min(1e-6)
            initial_state = torch.sum(initial_state * time_w_k, dim=-2, keepdim=True) / denom
        else:
            raise NotImplementedError

        # Decoder
        sol_z = self.ivp_solver(
            initial_state, times_out.unsqueeze(0))

        # Reconstruction/Modeling Loss
        data_out = data_out.unsqueeze(0).repeat(k_iwae, 1, 1, 1)
        mask_out = mask_out.unsqueeze(0).repeat(k_iwae, 1, 1, 1)

        if self.time_conditional_decoder:
            # 归一化时间到 [0,1] 以获得稳定的时间嵌入
            t = times_out
            t0 = t[:, :1]
            span = (t[:, -1:] - t[:, :1]).clamp_min(1e-6)
            t_norm = (t - t0) / span
            # 扩展到 [K,B,T,1]
            t_norm = t_norm.unsqueeze(0).unsqueeze(-1).expand(sol_z.shape[0], -1, -1, 1)
            t_feat = self.time_mlp(t_norm)
            fused = torch.cat([sol_z, t_feat], dim=-1)
            pred_x = self.dec_head(fused)
        else:
            pred_x = self.reconst_mapper(sol_z)
        rec_likelihood = compute_log_normal_pdf(
            data_out, mask_out, pred_x, self.obsrv_std, norm=self.norm)

        # Monitoring the reconstruction loss of Z
        ll_z = compute_log_normal_pdf(
            data_embeded.unsqueeze(0), lat_exist.unsqueeze(0), sol_z, self.obsrv_std, norm=self.norm)
        loss_ll_z = -torch.logsumexp(ll_z, 0).mean(dim=0)
        # sum out the traj dim
        loss = -torch.logsumexp(rec_likelihood - self.kl_coef * kldiv_z0, 0)
        # mean over the batch
        loss = torch.mean(loss, dim=0)
        assert not (torch.isnan(loss)).any()
        assert (not torch.isinf(loss).any())

        results["loss"] = loss + self.ratio_zz * loss_ll_z
        results['likelihood'] = torch.mean(rec_likelihood).detach()
        results['kldiv_z0'] = torch.mean(kldiv_z0).detach()
        results['loss_ll_z'] = loss_ll_z.detach()
        results["lat_variance"] = torch.mean(lat_variance).detach()

        forward_info = {'initial_state': initial_state,
                        'sol_z': sol_z,
                        'pred_x': pred_x}

        return results, forward_info
