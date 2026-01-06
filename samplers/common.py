from typing import Union, Type

import jax
import jax.numpy as jnp
import tqdm
from flax import nnx
from typing import List, Tuple, Dict, Any, Optional

from ..predictors import DiffusionPredictionTransform, EpsilonPredictionTransform
from ..schedulers import NoiseScheduler
from ..utils import clip_images
#from jax.experimental.shard_map import shard_map #multiple devices


class DiffusionSampler():
    """Base class for diffusion samplers"""

    def __init__(
        self,
        model: nnx.Module,
        noise_schedule: NoiseScheduler,
        model_output_transform: DiffusionPredictionTransform,
        #input_config: DiffusionInputConfig,
        guidance_scale: float = 0.0,
        #autoencoder: AutoEncoder = None,
        timestep_spacing: str = 'linear',
        is_clip:bool = True,
    ):
        self.model = model
        self.noise_schedule = noise_schedule
        self.model_output_transform = model_output_transform
        self.guidance_scale = guidance_scale
        self.timestep_spacing = timestep_spacing
        self.autoencoder=None

        # For Karras spacing if needed
        if hasattr(noise_schedule, 'min_inv_rho') and hasattr(noise_schedule, 'max_inv_rho'):
            self.min_inv_rho = noise_schedule.min_inv_rho
            self.max_inv_rho = noise_schedule.max_inv_rho

        if self.guidance_scale>0:
            #classifier free guidance
            print("Using classifier-free guidance")
            pass
        else:
            #Unconditional Sampling
            def sample_model(x_t,t,*conditioning_inputs):
                rates = self.noise_schedule.get_rates(t) #step->rate float->float
                c_in = self.model_output_transform.get_input_scale(rates)
                model_output = self.model(*self.noise_schedule.transform_inputs(x_t * c_in, t),
                                     *conditioning_inputs
                                    )
                x_0, eps = self.model_output_transform(x_t, model_output, t, self.noise_schedule)
                return x_0, eps, model_output

        def post_process(samples:jnp.ndarray):
            samples = clip_images(samples)
            return samples
        
        #JIT compile the sampling
        self.sample_model = jax.jit(sample_model)
        if is_clip:
            self.post_process = jax.jit(post_process)
        else:
            self.post_process = lambda x:x

    def sample_step(
        self, 
        current_samples: jnp.ndarray, 
        current_step, 
        model_conditioning_inputs=(None,), #For starred expression in model(...,*conditioning_inputs)
        next_step=None, 
        rngs:nnx.Rngs=nnx.Rngs(14),
    ) -> jnp.ndarray:
        
        step_ones = jnp.ones((len(current_samples),), dtype=jnp.int32)
        current_step = step_ones * current_step
        next_step = step_ones * next_step
        pred_images, pred_noise, _ = self.sample_model(
            current_samples, current_step, *model_conditioning_inputs
        )
        new_samples= self.take_next_step(
            current_samples=current_samples,
            reconstructed_samples=pred_images,
            pred_noise=pred_noise,
            current_step=current_step,
            next_step=next_step,
            rngs=rngs,
            model_conditioning_inputs=model_conditioning_inputs,
            sample_model_fn=self.sample_model,
        )
        return new_samples

    def take_next_step(
        self,
        current_samples,
        reconstructed_samples,
        model_conditioning_inputs,
        pred_noise,
        current_step,
        rngs:nnx.Rngs,
        sample_model_fn,
        next_step=1,
    )->jnp.ndarray:
        raise NotImplementedError("Subclasses must implement take_next_step method")
        

    def scale_steps(self,steps,training_N=1000):
        """Scale timesteps to match the noise schedule's range.
        """
        scale_factor = self.noise_schedule.max_timesteps/training_N #fixed!! 
        return steps * scale_factor

    def get_steps(self, start_step, end_step, diffusion_steps):
        step_range = start_step - end_step
        if diffusion_steps is None or diffusion_steps == 0:
            diffusion_steps = step_range
        diffusion_steps = min(diffusion_steps, step_range)
        
        # Linear spacing (default)
        if getattr(self, 'timestep_spacing', 'linear') == 'linear':
            steps = jnp.linspace(
                end_step, start_step,
                diffusion_steps, dtype=jnp.int16
            )[::-1]
        # Quadratic spacing (emphasizes early steps)
        elif self.timestep_spacing == 'quadratic':
            steps = jnp.linspace(0, 1, diffusion_steps) ** 2
            steps = (start_step - end_step) * steps + end_step
            steps = jnp.asarray(steps, dtype=jnp.int16)[::-1]
        # Karras spacing from the EDM paper - often gives better results with fewer steps
        elif self.timestep_spacing == 'karras':
            # Implementation based on the EDM paper's recommendations
            #sigma_min = end_step / start_step
            #sigma_max = 1.0
            sigma_min = 0.002
            sigma_max = 80
            rho = 7.0  # Karras paper default, controls the distribution
            
            # Create log-spaced steps in sigma space
            sigmas = jnp.exp(jnp.linspace(
                jnp.log(sigma_max), jnp.log(sigma_min), diffusion_steps
            ))
            steps = jnp.clip(
                (sigmas ** (1 / rho) - self.min_inv_rho) / 
                (self.max_inv_rho - self.min_inv_rho), 
                0, 1
            ) * start_step
            steps = jnp.asarray(steps, dtype=jnp.int16)
        # Exponential spacing (concentrates steps near the end)
        elif self.timestep_spacing == 'exponential':
            steps = jnp.linspace(0, 1, diffusion_steps)
            steps = jnp.exp(steps * jnp.log((start_step + 1) / (end_step + 1))) * (end_step + 1) - 1
            steps = jnp.clip(steps, end_step, start_step)
            steps = jnp.asarray(steps, dtype=jnp.int16)[::-1]
        # Fallback to linear spacing
        else:
            steps = jnp.linspace(
                end_step, start_step,
                diffusion_steps, dtype=jnp.int16
            )[::-1]
        return steps

    def _get_noise_parameters(self, resolution,image_channels, start_step):
        """Calculate common noise parameters for sample generation.
        
        Args:
            start_step: Starting timestep for noise generation
            
        Returns:
            Tuple of (variance, image_size, image_channels)
        """
        start_step = self.scale_steps(start_step)
        alpha_n, sigma_n = self.noise_schedule.get_rates(start_step)
        variance = jnp.sqrt(alpha_n ** 2 + sigma_n ** 2)
        
        image_size = resolution
        #image_channels = 3
        if self.autoencoder is not None:
            image_size = image_size // self.autoencoder.downscale_factor
            image_channels = self.autoencoder.latent_channels
            
        return variance, image_size, image_channels

    def _get_initial_samples(self, resolution,image_channels, batch_size, rngs: nnx.Rngs, start_step):
        """Generate initial noisy samples for image generation."""
        variance, image_size, image_channels = self._get_noise_parameters(resolution,image_channels,start_step)
        
        # Standard image generation
        return jax.random.normal(
            rngs(), 
            (batch_size, image_size, image_size, image_channels)
        ) * variance

    def _get_initial_sequence_samples(self, resolution, batch_size, sequence_length, rngs: nnx.Rngs, start_step):
        """Generate initial noisy samples for sequence data (video/audio)."""
        variance, image_size, image_channels = self._get_noise_parameters(resolution, start_step)
        
        # Generate sequence data (like video)
        return jax.random.normal(
            rngs(), 
            (batch_size, sequence_length, image_size, image_size, image_channels)
        ) * variance

    def _get_initial_1D_samples(self, resolution,image_channels, batch_size, rngs: nnx.Rngs, start_step):
        """Generate initial noisy samples for image generation."""
        variance, image_size, image_channels = self._get_noise_parameters(resolution,image_channels,start_step)
        
        # Standard image generation
        return jax.random.normal(
            rngs(), 
            (batch_size, image_size, image_channels)
        ) * variance 
        
    def generate_samples(
        self,
        #model:type[nnx.Module],
        num_samples:int,
        resolution:int,
        image_channels:int,
        is_1d:bool=False,
        sequence_length: int = None,
        diffusion_steps: int = 1000,
        start_step: int = None,
        end_step: int = 0,
        steps_override=None,
        priors=None,
        rngs:nnx.Rngs=nnx.Rngs(14),
        conditioning: List[Union[Tuple, Dict]] = None,
        model_conditioning_inputs: Tuple = None,
        #scale=1.
    )-> jnp.ndarray:

        #samples is x_T
        if start_step is None:
            start_step = self.noise_schedule.max_timesteps

        if priors is None:
            # whether vidios or images
            is_video = sequence_length is not None

            if is_video:
                samples = self._get_initial_sequence_samples(
                    resolution, num_samples, sequence_length, rngs, start_step
                )
            elif is_1d:
                samples = self._get_initial_1D_samples(
                    resolution, image_channels,num_samples,rngs,start_step)
                
            else:
                samples = self._get_initial_samples(resolution, image_channels,num_samples, rngs, start_step)
        else:
            print("Using priors")
            samples = priors

        # test for scaling samples
        #samples = samples*scale

        if conditioning is not None:
            if model_conditioning_inputs is not None:
                raise ValueError("Cannot provide both conditioning and model_conditioning_inputs")
            print("Processing raw conditioning inputs to generate model conditioning inputs")
            pass

        if model_conditioning_inputs is None:
            model_conditioning_inputs = []
        '''
        def sample_model_fn(x_t,t,*additional_inputs):
            return self.sample_model(x_t, t, *additional_inputs)
        '''
        
        @nnx.jit
        def sample_step(rngs, samples, current_step, next_step):
            samples = self.sample_step( 
                current_samples=samples,
                current_step=current_step,
                model_conditioning_inputs=model_conditioning_inputs,
                rngs=rngs, 
                next_step=next_step
            )
            return samples
        

        if start_step is None:
            #defualt value for star_step and end_step
            start_step = self.noise_schedule.max_timesteps
            end_step = 0

        if steps_override is not None:
            steps = steps_override
        else:
            steps = self.get_steps(start_step, end_step, diffusion_steps)

        for i in tqdm.tqdm(range(0, len(steps))):
            current_step = self.scale_steps(steps[i])
            next_step = self.scale_steps(steps[i+1] if i+1 < len(steps) else 0)

            if i != len(steps) - 1:
                samples = sample_step(
                    rngs, samples, current_step, next_step
                )
            else:
                step_ones = jnp.ones((samples.shape[0],), dtype=jnp.int32)
                samples, _, _ = self.sample_model(
                    samples, current_step * step_ones, *model_conditioning_inputs
                )
        return self.post_process(samples)

    def Repaint_samples(
        self,
        condition_mask:jnp.ndarray,
        target_sample:jnp.ndarray,
        num_samples:int,
        resolution:int,
        image_channels:int,
        is_1d:bool=False,
        diffusion_steps:int=1000,
        start_step:int=None,
        end_step:int=0,
        steps_override=None,
        inner_step:int=10,
        step_override=None,
        priors=None,
        rngs:nnx.Rngs=nnx.Rngs(14),
        model_conditioning_inputs= None,
    )->jnp.ndarray:
        if start_step is None:
            start_step = self.noise_schedule.max_timesteps

        if priors is None:
            if is_1d:
                samples = self._get_initial_1D_samples(
                    resolution,image_channels,num_samples,rngs,start_step)
            else:
                samples = self._get_initial_samples(
                    resolution,image_channels,num_samples,rngs,start_step)
        else:
            print("Using priors")
            samples=priors
        if model_conditioning_inputs is None:
            model_conditioning_inputs = []

        condition_mask = condition_mask.astype(bool)

        @nnx.jit
        def sample_step(rngs,samples,current_step,next_step):
            samples = self.sample_step(
                current_samples=samples,
                current_step=current_step,
                model_conditioning_inputs=model_conditioning_inputs,
                rngs=rngs,
                next_step=next_step
            )
            return samples

        @nnx.jit
        def forward_step(rngs,samples,current_step,next_step,condition_mask,target_sample):
            current_alpha,current_sigma = self.noise_schedule.get_rates(current_step)
            next_rates = self.noise_schedule.get_rates(next_step)
            _,next_sigma = next_rates
            target_sample,_ = jnp.broadcast_arrays(target_sample[None,...],samples)
            noise = jax.random.normal(rngs(), shape=target_sample.shape)
            #target_noisy,c_in,expected_output = self.model_output_transform.forward_diffusion(target_sample,noise,next_rates)
            target_noisy = target_sample+noise*next_sigma
            composited_sample = jnp.where(condition_mask,target_noisy,samples)
            #forward add noise
            noise_back = jax.random.normal(rngs(),shape=target_sample.shape)
            return composited_sample + jnp.sqrt(jnp.power(current_sigma,2)-jnp.power(next_sigma,2))*noise_back

        if steps_override is not None:
            steps = steps_override
        else:
            steps = self.get_steps(start_step, end_step, diffusion_steps)

        for i in tqdm.tqdm(range(0,len(steps))):
            current_step = self.scale_steps(steps[i])
            next_step = self.scale_steps(steps[i+1] if i+1 < len(steps) else 0)

            if i != len(steps) -1 :
                for j in range(inner_step-1):
                    samples = sample_step(
                        rngs,samples,current_step,next_step
                    )
                    samples = forward_step(
                        rngs,samples,current_step,next_step,condition_mask,target_sample
                    )
                samples = sample_step(
                        rngs,samples,current_step,next_step
                )
            
            else:
                step_ones = jnp.ones((samples.shape[0],), dtype=jnp.int32)
                samples, _, _ = self.sample_model(
                    samples, current_step * step_ones, *model_conditioning_inputs
                )
            
        return self.post_process(samples)