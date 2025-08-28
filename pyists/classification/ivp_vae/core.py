"""
The core wrapper assembles the submodules of PatchTST imputation model
and takes over the forward progress of the algorithm.
"""
from typing import Optional

import torch
import torch.nn as nn

from pyists.net.modules.ivpvae import IVPVAE_Class
import torch.nn.functional as F

from pyists.net.modules.ivpvae.utils import build_ivp_solver, Embedding_MLP, Reconst_Mapper_MLP, init_network_weights


class Classifier(nn.Module):
    def __init__(self, in_dim, n_classes):
        super().__init__()
        output_dim = n_classes
            
        self.layers = nn.Sequential(
            nn.Linear(in_dim, 300),
            nn.ReLU(),
            nn.Linear(300, 300),
            nn.ReLU(),
            nn.Linear(300, output_dim),
        )
        init_network_weights(self.layers, method='kaiming_uniform_')

    def forward(self, x):
        return self.layers(x)


class _IVPVAE(nn.Module):
    def __init__(
            self,
            variable_num,
            hidden_dim,
            hidden_layers,
            activation,
            final_activation,
            odenet,
            ode_solver,
            solver_step,
            atol,
            rtol,
            flow_layers,
            time_net,
            time_hidden_dim,
            latent_dim,
            obsrv_std,
            prior_mu,
            prior_std,
            extrap_full,
            combine_methods,
            norm,
            kl_coef,
            ratio_zz,
            ivp_solver,
            classifier_input='z0',
            num_classes=2,
            static_dim=0,
            class_weight=None,
    ):
        super(_IVPVAE, self).__init__()

        self.static_dim = static_dim
        self.class_weight = class_weight

        # 初始化子模块
        embedding_nn, ivp_solver_model, reconst_mapper = self.init_components(
            variable_num, hidden_dim, hidden_layers, ivp_solver, odenet, 
            activation, final_activation, ode_solver, solver_step, atol, 
            rtol, flow_layers, time_net, time_hidden_dim, latent_dim
        )

        self.encoder = IVPVAE_Class(
            variable_num=variable_num,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            activation=activation,
            final_activation=final_activation,
            odenet=odenet,
            ode_solver=ode_solver,
            solver_step=solver_step,
            atol=atol,
            rtol=rtol,
            flow_layers=flow_layers,
            time_net=time_net,
            time_hidden_dim=time_hidden_dim,
            latent_dim=latent_dim,
            obsrv_std=obsrv_std,
            prior_mu=prior_mu,
            prior_std=prior_std,
            extrap_full=extrap_full,
            combine_methods=combine_methods,
            norm=norm,
            kl_coef=kl_coef,
            ratio_zz=ratio_zz,
            ivp_solver=ivp_solver,
            classifier_input=classifier_input,
            embedding_nn=embedding_nn,
            reconst_mapper=reconst_mapper,
        )

        self.classifier = Classifier(latent_dim + static_dim, num_classes)

    def forward(self, inputs: dict, training: bool = True) -> dict:
        X, time_steps, missing_mask = (inputs["X"], inputs["time_steps"], inputs["missing_mask"])
        batch = {
            "times_in": time_steps,
            "data_in": X,
            "mask_in": missing_mask,
        }
        
        # Add output fields if available (for training)
        if "times_out" in inputs:
            batch["times_out"] = inputs["times_out"]
            batch["data_out"] = inputs["data_out"]
            batch["mask_out"] = inputs["mask_out"]

        hidden = self.encoder.compute_prediction_results(batch, k_iwae=1)
        if self.static_dim > 0:
            hidden = torch.cat([hidden, inputs["static"]], dim=1)
        hidden = hidden.squeeze(0)
        classification_pred = self.classifier(hidden)

        # ensemble the results as a dictionary for return
        results = {
            "classification_pred": classification_pred,
        }

        # if in training mode, return results with losses
        if training:
            classification_loss = F.cross_entropy(classification_pred, inputs["label"], weight=self.class_weight)
            results["loss"] = classification_loss

        return results

    @staticmethod
    def init_components(
            variable_num,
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
            latent_dim,
    ):
        embedding_nn = Embedding_MLP(variable_num, latent_dim)

        ivp_solver = build_ivp_solver(hidden_dim,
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
                                      latent_dim)

        reconst_mapper = Reconst_Mapper_MLP(latent_dim, variable_num)

        return embedding_nn, ivp_solver, reconst_mapper
