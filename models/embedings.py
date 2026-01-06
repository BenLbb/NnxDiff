import jax
import jax.numpy as jnp
from flax import nnx
from typing import Any, Optional,Callable
import einops
from flax.typing import Dtype, PrecisionLike

def unpatchify(x, channels=3):
    #(B,H*W/(P*P),P*P*C)->BHWC
    patch_size = int((x.shape[2] // channels) ** 0.5)
    h = w = int(x.shape[1] ** .5)
    assert h * w == x.shape[1] and patch_size ** 2 * \
        channels == x.shape[2], f"Invalid shape: {x.shape}, should be {h*w}, {patch_size**2*channels}"
    x = einops.rearrange(
        x, 'B (h w) (p1 p2 C) -> B (h p1) (w p2) C', h=h, p1=patch_size, p2=patch_size)
    return x

class PatchEmbedding(nnx.Module):
    def __init__(self,
                 patch_size:int,
                 channels:int,
                 embedding_dim:int,
                 rngs:nnx.Rngs=None,
                 dtype:Any=jnp.float32,
                 precision:Any=jax.lax.Precision.HIGH):
    #use convolution for patch extraction and linear projection
        self.proj = nnx.Conv(in_features=channels,
                         out_features=embedding_dim,
                         kernel_size=(patch_size,patch_size),
                         strides=(patch_size,patch_size),
                         dtype=dtype,
                         precision=precision,
                         rngs=rngs,
                        )
        self.patch_size = patch_size
        self.embedding_dim = embedding_dim
    def __call__(self,x):
        batch,height,width,channels = x.shape
        assert height%self.patch_size == 0 and width % self.patch_size == 0, "Image dimensions must be divisible by patch size"

        x = self.proj(x)
        x = jnp.reshape(x,(batch,-1,self.embedding_dim))
        return x


def _rotate_half(x: jax.Array) -> jax.Array:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return jnp.concatenate((-x2, x1), axis=-1)

class RotaryEmbedding(nnx.Module):
    def __init__(self,
                 dim:int,
                 seq_len:int,
                 max_seq_len:int=4096,
                 base:int = 10000,
                 dtype:Dtype = jnp.float32,
                ):
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len
        inv_freq = 1.0/(base**(jnp.arange(0,dim,2,dtype=dtype)/dim))
        t = jnp.arange(max_seq_len,dtype=dtype)
        freqs = jnp.outer(t,inv_freq)
        assert seq_len<=max_seq_len, "seq_len must be less than max_seq_len!"
        self.freqs_cos = nnx.Variable(jnp.cos(freqs)[:seq_len,:]) # (seq_len,dim/2)
        self.freqs_sin = nnx.Variable(jnp.sin(freqs)[:seq_len,:]) # (seq_len,dim/2)
    def __call__(self,
                 x:jax.Array,
                )->jax.Array:
        if x.ndim == 4: #batch,head,sequence,dimension, BHSD
            cos_freqs = jnp.expand_dims(self.freqs_cos,axis=(0,1))
            sin_freqs = jnp.expand_dims(self.freqs_sin,axis=(0,1))
        elif x.ndim ==3: #BSD
            cos_freqs = jnp.expand_dims(self.freqs_cos,axis=0)
            sin_freqs = jnp.expand_dims(self.freqs_sin,axis=0)

        cos_freqs = jnp.concatenate([cos_freqs,cos_freqs],axis=-1) #...,SD
        sin_freqs = jnp.concatenate([sin_freqs,sin_freqs],axis=-1)

        x_rotated = x*cos_freqs+_rotate_half(x)*sin_freqs
        return x_rotated.astype(x.dtype)

class FourierEmbedding(nnx.Module):
    def __init__(self,
                 time_features:int,
                 scale:int = 16,
                 rngs:nnx.Rngs=nnx.Rngs(42)
                ):
        self.freqs = nnx.Variable(jax.random.normal(rngs(),(time_features//2,),dtype=jnp.float32)*scale)

    def __call__(self,x):
        x = jax.lax.convert_element_type(x,jnp.float32)
        emb = x[:,None] * (2*jnp.pi*self.freqs)[None,:]
        emb = jnp.concatenate([jnp.sin(emb),jnp.cos(emb)],axis=-1)
        return emb


