import jax.numpy as jnp
from functools import partial
from flax import nnx
import jax

def clip_images(images, clip_min=-1, clip_max=1):
    return jnp.clip(images, clip_min, clip_max)

def data_sampler(batch_size,data):
    @partial(nnx.jit,static_argnames=['batch_size'])
    def batch_sampler(batch_size:int,rngs:nnx.Rngs,data:jax.Array):
        index = jax.random.randint(rngs(),shape=(batch_size,),minval=0,maxval=data.shape[0])
        data_batch = data[index,...]
        return data_batch
    return partial(batch_sampler, batch_size=batch_size,data=data)



