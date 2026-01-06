import jax
import jax.numpy as jnp
from flax import nnx
from .common import DiffusionSampler
from ..schedulers import GeneralizedNoiseScheduler


class RK4Sampler(DiffusionSampler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert issubclass(type(self.noise_schedule), GeneralizedNoiseScheduler), "Noise schedule must be a GeneralizedNoiseScheduler"
        
        @nnx.jit
        def get_derivative(x_t,sigma,model_conditioning_inputs)->jnp.ndarray:
            t = self.noise_schedule.get_timesteps(sigma)
            x_0, eps, _ = self.sample_model(x_t, t, *model_conditioning_inputs)
            return eps

        self.get_derivative = get_derivative
    
    def sample_step(self,
                    current_samples:jnp.ndarray, 
                    current_step, 
                    model_conditioning_inputs, 
                    next_step=None,
                    rngs:nnx.Rngs=nnx.Rngs(14),) -> jnp.ndarray:
        step_ones = jnp.ones((current_samples.shape[0], ), dtype=jnp.int32)
        current_step = step_ones * current_step
        next_step = step_ones * next_step
        _, current_sigma = self.noise_schedule.get_rates(current_step)
        _, next_sigma = self.noise_schedule.get_rates(next_step)

        dt = next_sigma - current_sigma

        k1 = self.get_derivative(current_samples, current_sigma, model_conditioning_inputs)
        k2 = self.get_derivative(current_samples + 0.5 * k1 * dt, current_sigma + 0.5 * dt, model_conditioning_inputs)
        k3 = self.get_derivative(current_samples + 0.5 * k2 * dt, current_sigma + 0.5 * dt, model_conditioning_inputs)
        k4 = self.get_derivative(current_samples + k3 * dt, current_sigma + dt,  model_conditioning_inputs)
        next_samples = current_samples + (((k1 + 2 * k2 + 2 * k3 + k4) * dt) / 6)
        return next_samples
            
            
        
    