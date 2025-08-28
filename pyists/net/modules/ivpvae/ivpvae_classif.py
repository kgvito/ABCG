"""

"""

from pyists.net.modules.ivpvae import IVPVAE


class IVPVAE_Class(IVPVAE):
    def __init__(
            self,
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
            obsrv_std,
            prior_mu,
            prior_std,
            extrap_full,
            combine_methods,
            norm,
            kl_coef,
            ratio_zz,
            classifier_input='z0',
            embedding_nn=None,
            reconst_mapper=None,
    ):

        super().__init__(
            variable_num=variable_num,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            ivp_solver=ivp_solver,
            odenet=odenet,
            activation=activation,
            final_activation=final_activation,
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
            embedding_nn=embedding_nn,
            reconst_mapper=reconst_mapper,
            )

        # Classification
        self.latent_dim = latent_dim
        self.classifier_input = classifier_input



    def compute_prediction_results(self, batch, k_iwae=1):

        results, forward_info = self.forward(batch, k_iwae)

        if self.classifier_input == 'z0':
            x_input = forward_info['initial_state']
        elif self.classifier_input == 'zn':
            x_input = forward_info['sol_z'][:, :, -1, :]
        else:
            raise NotImplementedError

        return x_input.squeeze(-2)
