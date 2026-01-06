import jax
import jax.numpy as jnp
from typing import Union


def get_coeff_shapes_tuple(array):
    '''
    return shape of array
    '''
    shape_tuple = (-1,) + (1,) * (array.ndim - 1)
    return shape_tuple


def reshape_rates(rates:tuple[jnp.ndarray, jnp.ndarray], shape=(-1, 1, 1, 1)) -> tuple[jnp.ndarray, jnp.ndarray]:
    '''
    p(x;c)=N(x;s(t)x_0,s^2c^2I)
    rate = (s,sc)
    return reshaped rate in form of shape
    '''
    signal_rates, noise_rates = rates
    signal_rates = jnp.reshape(signal_rates, shape)
    noise_rates = jnp.reshape(noise_rates, shape)
    return signal_rates, noise_rates

class NoiseScheduler():
    def __init__(self,
                 max_timesteps=1.0,
                 min_timesteps=0.0,
                 shape=(-1,1,1,1),
                 dtype=jnp.float32,
                 clip_min=-1.0,
                 clip_max=1.0,
                 #mean_data=0.0,
                 sigma_data=0.5,
                 sigma_max=80,
                 sigma_min=0.002,
                 epsilon = 1e-12,
                 *args,
                 **kwargs,
                ):
        self.max_timesteps=max_timesteps
        self.min_timesteps=min_timesteps
        self.dtype=dtype
        self.clip_min=clip_min
        self.clip_max=clip_max
        self.shape=shape
        #self.mean_data=mean_data
        self.sigma_data=sigma_data
        self.sigma_max=sigma_max
        self.sigma_min=sigma_min
        self.epsilon = epsilon

        if type(max_timesteps) == int and timesteps > 1:
            timestep_generator = lambda rngs, batch_size, max_timesteps = max_timesteps,min_timesteps=min_timesteps: jax.random.randint(rngs(), (batch_size,), min_timesteps, max_timesteps)
        else:
            timestep_generator = lambda rngs, batch_size, max_timesteps = max_timesteps,min_timesteps=min_timesteps: jax.random.uniform(rngs(), (batch_size,), minval=min_timesteps, maxval=max_timesteps)
        self.timestep_generator = timestep_generator

    def generate_timesteps(self, batch_size, rngs) -> jnp.ndarray:
        timesteps = self.timestep_generator(rngs, batch_size, self.max_timesteps,self.min_timesteps)
        return timesteps

    def get_weights(self,steps):
        raise NotImplementedError

    def get_rates(self, steps) -> tuple[jnp.ndarray, jnp.ndarray]:
        '''
        return:
            rate = (s,sc)
        '''
        raise NotImplementedError

    def get_forward_coef(self,steps) -> tuple[jnp.ndarray, jnp.ndarray]:
        '''
        return:
            coefficients: (f,g)
        '''
        raise NotImplementedError

    def get_backward_coef(self,steps)-> tuple[jnp.ndarray, jnp.ndarray]:
        '''
        return:
            (f+0.5g^2*socre,g)
        '''

    def add_noise(self, images, noise, steps) -> jnp.ndarray:
        '''
        input:
            x0,epsilon,t
        return: 
            xt=s(t)*x0+s(t)c(t)*epsilon
        '''
        signal_rates, noise_rates = self.get_rates(steps, shape=get_coeff_shapes_tuple(images))
        return signal_rates * images + noise_rates * noise

    def remove_all_noise(self, noisy_images, noise, steps, clip_denoised=True, rates=None):
        '''
        input:
            xt,epsilon
        return:
            x_0=(xt-s(t)c(t)*epsilon)/s(t)
            note: epsilon should be a predicted value
        '''
        signal_rates, noise_rates = self.get_rates(steps)
        x_0 = (noisy_images - noise * noise_rates) / signal_rates
        return x_0

    def transform_inputs(self,x,steps)-> tuple[jnp.ndarray, jnp.ndarray]:
        '''
        input:
            x
        return:
            c_in*x,c_noise,steps
        '''
        c_in = jnp.ones_like(x)
        c_noise = steps
        
        return c_in*x,c_noise

    
        

    
        
            

        
        
        