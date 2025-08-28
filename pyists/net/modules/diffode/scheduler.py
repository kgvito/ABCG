import torch
import torch.nn as nn
import numpy as np


class DDPMScheduler:
    """DDPM (Denoising Diffusion Probabilistic Models) Scheduler."""
    
    def __init__(
        self,
        num_train_timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="linear",
        clip_sample=True,
        device="cpu"
    ):
        self.num_train_timesteps = num_train_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_schedule = beta_schedule
        self.clip_sample = clip_sample
        self.device = device
        
        # Create beta schedule
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps, device=device)
        elif beta_schedule == "cosine":
            self.betas = self._cosine_beta_schedule(num_train_timesteps, device=device)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
            
        # Precompute useful values
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.ones(1, device=device), self.alphas_cumprod[:-1]])
        
        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        
    def _cosine_beta_schedule(self, timesteps, s=0.008, device="cpu"):
        """Cosine beta schedule as proposed in https://arxiv.org/abs/2102.09672."""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, device=device)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
        
    def add_noise(self, original_samples, noise, timesteps):
        """
        Add noise to the original samples according to the noise schedule.
        
        Args:
            original_samples: Original samples tensor
            noise: Noise tensor (same shape as original_samples)
            timesteps: Timesteps tensor
            
        Returns:
            Noisy samples tensor
        """
        # Ensure all tensors are on the same device as original_samples
        device = original_samples.device
        if timesteps.device != device:
            timesteps = timesteps.to(device)
        if self.sqrt_alphas_cumprod.device != device:
            self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
            self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
            
        sqrt_alpha_prod = self.sqrt_alphas_cumprod[timesteps]
        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod[timesteps]
        
        # Reshape for broadcasting
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
            
        noisy_samples = sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
        return noisy_samples
        
    def step(self, model_output, timestep, sample, generator=None):
        """
        Predict the sample at the previous timestep by reversing the SDE.
        
        Args:
            model_output: Direct output from learned diffusion model
            timestep: Current discrete timestep in the diffusion chain
            sample: Current instance of sample being created by diffusion process
            generator: Random number generator
            
        Returns:
            Dictionary with 'prev_sample' key containing the predicted sample at t-1
        """
        t = timestep
        
        # 1. Compute alphas, betas
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod_prev[t]
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        
        # 2. Compute predicted original sample from predicted noise
        pred_original_sample = (sample - beta_prod_t.sqrt() * model_output) / alpha_prod_t.sqrt()
        
        # 3. Clip predicted x_0
        if self.clip_sample:
            pred_original_sample = torch.clamp(pred_original_sample, -1, 1)
            
        # 4. Compute coefficients for pred_original_sample and current sample
        pred_original_sample_coeff = (alpha_prod_t_prev.sqrt() * self.betas[t]) / beta_prod_t
        current_sample_coeff = self.alphas[t].sqrt() * beta_prod_t_prev / beta_prod_t
        
        # 5. Compute predicted previous sample
        pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff * sample
        
        # 6. Add noise
        variance = 0
        if t > 0:
            device = model_output.device
            noise = torch.randn(model_output.shape, generator=generator, device=device, dtype=model_output.dtype)
            variance = (self.posterior_variance[t].sqrt()) * noise
            
        pred_prev_sample = pred_prev_sample + variance
        
        return {"prev_sample": pred_prev_sample}
        
    def set_timesteps(self, num_inference_steps, device=None):
        """
        Sets the discrete timesteps used for the diffusion chain.
        
        Args:
            num_inference_steps: Number of diffusion steps used when generating samples
            device: Device to put the timesteps on
        """
        if device is None:
            device = self.device
            
        self.num_inference_steps = num_inference_steps
        step_ratio = self.num_train_timesteps // self.num_inference_steps
        timesteps = (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.int64)
        self.timesteps = torch.from_numpy(timesteps).to(device)
        
    def sample(self, model, shape, device=None, generator=None, num_inference_steps=50, **model_kwargs):
        """
        Generate samples using the reverse diffusion process.
        
        Args:
            model: The diffusion model
            shape: Shape of the samples to generate
            device: Device to generate samples on
            generator: Random number generator
            num_inference_steps: Number of denoising steps
            **model_kwargs: Additional keyword arguments for the model
            
        Returns:
            Generated samples
        """
        if device is None:
            device = self.device
            
        # Set timesteps
        self.set_timesteps(num_inference_steps, device)
        
        # Initialize with random noise
        sample = torch.randn(shape, generator=generator, device=device)
        
        # Denoising loop
        for t in self.timesteps:
            # Predict noise
            with torch.no_grad():
                noise_pred = model(sample, t.unsqueeze(0).expand(sample.shape[0]), **model_kwargs)
                
            # Compute previous sample
            step_output = self.step(noise_pred, t, sample, generator)
            sample = step_output["prev_sample"]
            
        return sample