import jax
import jax.numpy as jnp
from .common import DiffusionSampler
from flax import nnx

class Karras_sampler(DiffusionSampler):
    def __init__(self,*args,rho=7.0,S_noise=1.003,S_churn=40.0,S_tmin=0.05,S_tmax=50.0,sample_steps=100,**kwargs):
        super().__init__(*args,**kwargs)
        self.rho = rho
        self.S_noise = S_noise
        self.S_churn = S_churn
        self.S_tmin = S_tmin
        self.S_tmax = S_tmax
        self.sample_steps = sample_steps
        
    def sample_step(self,
                    current_samples,
                    current_step,
                    model_conditioning_inputs=(None,),
                    next_step=None,
                    rngs:nnx.Rngs=nnx.Rngs(14),
                   )->jnp.ndarray:
        
        step_ones = jnp.ones((len(current_samples),), dtype=jnp.int32)
        current_step = step_ones*current_step
        next_step = step_ones*next_step
        
        current_alpha, current_sigma = self.noise_schedule.get_rates(current_step) #shape=(-1,1,1)
        next_alpha, next_sigma = self.noise_schedule.get_rates(next_step)

        gamma_base = jnp.minimum(jnp.sqrt(2)-1,self.S_churn/self.sample_steps)
        gamma_value=  jnp.where(
            (current_sigma[0] >self.S_tmin) & (current_sigma[0] < self.S_tmax),
            gamma_base,
            0.0
        )
        epsilon = jax.random.normal(key=rngs(),shape=current_samples.shape)*self.S_noise
        
        hat_sigma = current_sigma*(1+gamma_value)
        hat_step = self.noise_schedule.get_timesteps(hat_sigma)
        hat_samples = current_samples+jnp.sqrt(jnp.power(hat_sigma,2)-jnp.power(current_sigma,2))*epsilon
        
        hat_images,hat_noise,_ = self.sample_model(
            hat_samples,hat_step,*model_conditioning_inputs)
        dx_0 = hat_noise
        dt = next_sigma-hat_sigma
        new_samples = hat_samples+ dx_0*dt
        next_x_0,next_noise,_ = self.sample_model(
            new_samples,next_step,*model_conditioning_inputs
        )
        dx_1 = next_noise
        final_next_samples = hat_samples+0.5*(dx_0+dx_1)*dt
        return final_next_samples
    
        

        
        
        
        

        
        