import jax
import jax.numpy as jnp
from flax import nnx
from typing import Any, Optional,Callable
import einops
import functools
from flax.typing import Dtype, PrecisionLike
from .embedings import RotaryEmbedding

class RoPEAttention(nnx.Module):
    """Rotary Position Embedding Attention"""
    def __init__(
        self,
        seq_len:int,
        in_dim:int,
        #qkv_dim:int|None=None,
        out_dim:int|None=None,
        heads:int=4,
        dim_head:int=64,
        #rope_emb:Optional[Any] = None,
        max_seq_len:int=4096,
        base:int = 10000,
        dtype: jnp.dtype = jnp.float32,
        precision:Any=jax.lax.Precision.HIGH,
        use_bias:bool=True,
        #force_fp32_for_softmax:bool=True,
        rngs:Optional[nnx.Rngs]=None,
    ):
        self.seq_len = seq_len
        self.in_dim = in_dim
        #self.qkv_dim = qkv_dim
        self.out_dim = out_dim or in_dim
        #self.query_dim = query_dim
        self.heads = heads
        self.dim_head = dim_head
        #self.rope_emb = rope_emb
        self.dtype = dtype
        self.precision = precision
        self.use_bias = use_bias
        #self.force_fp32_for_softmax = force_fp32_for_softmax

        if rngs is None:
            rngs = nnx.Rngs(0)
        
        self.inner_dim = self.dim_head*self.heads
        
        linear_general = functools.partial(
            nnx.LinearGeneral,
            out_features=(self.heads,self.dim_head),
            dtype = self.dtype,
            precision=self.precision,
            use_bias=self.use_bias,
        )
        self.query = linear_general(self.in_dim,rngs=rngs)
        self.key = linear_general(self.in_dim,rngs=rngs)
        self.value = linear_general(self.in_dim,rngs=rngs)
        self.out = nnx.LinearGeneral(
            in_features=(self.heads,self.dim_head),
            out_features=self.out_dim,
            axis=(-2,-1),
            precision=self.precision,
            dtype=self.dtype,
            use_bias=self.use_bias,
            rngs=rngs
        )
        self.rope_emb = RotaryEmbedding(dim=dim_head,
                                        seq_len=seq_len,
                                        max_seq_len=max_seq_len,
                                        base=base
                                       )
        
    def __call__(self,x,context=None):
        orig_x_shape = x.shape
        is_4d = len(orig_x_shape) == 4
        if is_4d:
            B,H,W,C = x.shape
            seq_len = H*W
            x = x.reshape((B,seq_len,C))
        else:
            B,seq_len,C = x.shape
        assert seq_len == self.seq_len, f"seq_len must be equal to self.seq_len, but got seq_len={seq_len} and self.seq_len={self.seq_len}"

        context = x if context is None else context
        if len(context.shape) == 4:
            _B,_H,_W,_C = context.shape
            context_seq_len = _H*_W
            context = context.reshape((B,context_seq_len,_C))

        query = self.query(x) #[B,S,H,D]
        key = self.key(context) #[B,Sc,H,D]
        value = self.value(context) #[B,Sc,H,D]

        query = einops.rearrange(query,'b s h d -> b h s d')
        key = einops.rearrange(key,'b s h d -> b h s d')

        query = self.rope_emb(query)
        key = self.rope_emb(key)

        query = einops.rearrange(query,'b h s d -> b s h d')
        key = einops.rearrange(key,'b h s d -> b s h d')

        hidden_states = nnx.dot_product_attention(
            query,key,value,dtype=self.dtype,broadcast_dropout=False,
            dropout_rng=None,precision=self.precision,
            deterministic=True
        )
        proj = self.out(hidden_states)

        if is_4d:
            proj = proj.reshape(orig_x_shape)
        return proj





