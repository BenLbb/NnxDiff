import jax.numpy as jnp
from .common import GeneralizedNoiseScheduler
import math
import jax
from flax import nnx

class EDMSampleScheduler(GeneralizedNoiseScheduler):
    def __init__(self, 
                 timesteps=1.0,
                 shape=(-1,1,1,1),
                 sigma_min=0.002, 
                 sigma_max=80, 
                 rho=7., 
                 sigma_data=0.5,
                 *args, 
                 **kwargs):
        super().__init__(timesteps=timesteps, shape=shape,sigma_min=sigma_min, sigma_max=sigma_max, sigma_data=sigma_data, *args, **kwargs)
        self.min_inv_rho = sigma_min ** (1 / rho)
        self.max_inv_rho = sigma_max ** (1 / rho)
        self.rho = rho
        
    def get_sigmas(self, steps) -> jnp.ndarray:
        # steps=0 when x0(denoisy image) and steps=max_timesteps when xT(noisy image)
        # steps = (self.max_timesteps->0)
        # Ensure steps are properly normalized and clamped to avoid edge cases
        ramp = jnp.clip(1 - steps / self.max_timesteps, 0.0, 1.0)
        sigmas = (self.max_inv_rho + ramp * (self.min_inv_rho - self.max_inv_rho)) ** self.rho
        return sigmas
        
    def get_weights(self, steps) -> jnp.ndarray:
        sigma = self.get_sigmas(steps)
        # Add epsilon for numerical stability
        epsilon = 1e-6
        weights = ((sigma ** 2 + self.sigma_data ** 2) / ((sigma * self.sigma_data) ** 2 + epsilon))
        return weights.reshape(self.shape)
    
    def transform_inputs(self, x, steps, num_discrete_chunks=1000) -> tuple[jnp.ndarray, jnp.ndarray]:
        '''
        steps->sigma->c_noise(sigma)
        '''
        sigmas = self.get_sigmas(steps)
        # Avoid log(0) by adding a small epsilon
        epsilon = 1e-12
        sigmas = jnp.log(sigmas + epsilon) / 4
        return x, sigmas
    
    def get_timesteps(self, sigmas:jnp.ndarray) -> jnp.ndarray:
        sigmas = sigmas.reshape(-1)
        # Add epsilon for numerical stability
        epsilon = 1e-12
        inv_rho = (sigmas + epsilon) ** (1 / self.rho)
        # Ensure proper clamping to avoid numerical issues
        denominator = (self.min_inv_rho - self.max_inv_rho)
        if abs(denominator) < 1e-7:
            denominator = jnp.sign(denominator) * 1e-7
        ramp = jnp.clip((inv_rho - self.max_inv_rho) / denominator, 0.0, 1.0)
        steps = jnp.clip(1 - ramp, 0.0, 1.0) * self.max_timesteps
        return steps
    
    def generate_timesteps(self, batch_size, rngs:nnx.Rngs) -> jnp.ndarray:
        timesteps = super().generate_timesteps(batch_size, rngs)
        timesteps = timesteps.astype(jnp.float32)
        return timesteps

class SimpleExpNoiseScheduler(EDMSampleScheduler):
    def __init__(self, timesteps, shape=(-1,1,1,1),sigma_min=0.002, sigma_max=80, rho=7., sigma_data=0.5, *args, **kwargs):
        super().__init__(timesteps=timesteps, shape=shape,sigma_min=sigma_min, sigma_max=sigma_max, sigma_data=sigma_data, *args, **kwargs)
        if type(timesteps) == int and timesteps > 1:
            n = timesteps
        else:
            n = 1000
        self.sigmas = jnp.exp(jnp.linspace(math.log(sigma_min), math.log(sigma_max), n))

    def get_sigmas(self, steps) -> jnp.ndarray:
        steps = jnp.int16(steps)
        return self.sigmas[steps]

class EDMTrainScheduler(EDMSampleScheduler):
    def __init__(self, timesteps, shape=(-1,1,1,1),sigma_min=0.002, sigma_max=80, rho=7., sigma_data=0.5, *args, **kwargs):
        super().__init__(timesteps=timesteps,shape=shape, sigma_min=sigma_min, sigma_max=sigma_max, sigma_data=sigma_data, *args, **kwargs)

    def get_sigmas(self, steps, std=1.2, mean=-1.2) -> jnp.ndarray:
        space = steps / self.max_timesteps
        # space = jax.scipy.special.erfinv(self.erf_sigma_min + steps * (self.erf_sigma_max - self.erf_sigma_min))
        return jnp.exp(space * std + mean)
    
    def generate_timesteps(self, batch_size, rngs:nnx.Rngs()) -> jnp.ndarray:
        timesteps = jax.random.normal(rngs(), (batch_size,), dtype=jnp.float32)
        return timesteps