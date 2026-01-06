import jax
import jax.numpy as jnp
from flax import nnx
from typing import Any, Optional,Callable
import einops
from flax.typing import Dtype, PrecisionLike
from .attentions import RoPEAttention
from .embedings import unpatchify,PatchEmbedding,FourierEmbedding
from .embedings1d import Tokenizer

class AdaLNParams(nnx.Module):
    def __init__(self,
                 time_features:int,
                 features:int,
                 dtype:jnp.dtype=jnp.float32,
                 rngs:nnx.Rngs=nnx.Rngs(0),
                 precision:Any=jax.lax.Precision.HIGH,
                ):
        self.dense = nnx.Linear(time_features,
                                6*features,
                                kernel_init = nnx.initializers.zeros_init(),
                                dtype=dtype,
                                precision=precision,
                                rngs=rngs,
                               )
    def __call__(self,conditioning):
        #(B,1,D_conditioning)
        if conditioning.ndim == 2:
            conditioning = jnp.expand_dims(conditioning,axis=1)
        ada_params = self.dense(conditioning)
        return ada_params

class TimeProjection(nnx.Module):
    def __init__(self,
                 in_features:int,
                 widen_features:int,
                 activation:Callable=jax.nn.gelu,
                 rngs:nnx.Rngs=nnx.Rngs(0)
                ):
        self.proj1 = nnx.LinearGeneral(
            in_features=in_features,
            out_features=widen_features,
            rngs=rngs
        )
        self.act = activation
        self.proj2 = nnx.LinearGeneral(
            in_features=widen_features,
            out_features=widen_features,
            rngs=rngs
        )

    def __call__(self,x):
        x = self.proj1(x)
        x = self.act(x)
        x = self.proj2(x)
        x = self.act(x)
        return x

class Mlp(nnx.Module):
    def __init__(self,
                 features,
                 hidden_features,
                 dtype=None,
                 precision=None,
                 rngs=None,
                 activation=nnx.gelu):
        self.fc1 = nnx.Linear(
            in_features=features,
            out_features=hidden_features,
            dtype=dtype,
            precision=precision,
            rngs=rngs,
        )
        self.activation = activation

        self.fc2 = nnx.Linear(
            in_features=hidden_features,
            out_features=features,
            dtype=dtype,
            precision=precision,
            rngs=rngs,
        )
    def __call__(self,x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x

class TimeEmbedding(nnx.Module):
    def __init__(self, emb_features, mlp_ratio=4.0, 
                 dtype=None, precision=None, rngs=None):
        self.fourier_embed = FourierEmbedding(
            time_features=emb_features,
            rngs=rngs
        )
        self.time_proj = TimeProjection(
            in_features=emb_features,
            widen_features=int(emb_features * mlp_ratio),
            rngs=rngs
        )
        self.linear = nnx.Linear(
            in_features=int(emb_features * mlp_ratio),
            out_features=emb_features,
            dtype=dtype,
            precision=precision,
            rngs=rngs
        )

    def __call__(self, t):
        x = self.fourier_embed(t)
        x = self.time_proj(x)
        x = self.linear(x)
        return x
    


class DiTBlock(nnx.Module):
    def __init__(self,
                 time_features:int,
                 seq_len:int,
                 features:int,
                 num_heads:int,
                 #rope_emb:RotaryEmbedding,
                 max_seq_len:int=4096,
                 base:int = 10000,
                 mlp_ratio:int=4,
                 dropout_rate:float=0.0,
                 dtype:Optional[Dtype] = None,
                 precision:PrecisionLike = None,
                 rngs:nnx.Rngs = nnx.Rngs(14),
                 norm_epsilon:float=1e-5,
                 use_gating:bool = True,
                ):
        hidden_features =  int(features*mlp_ratio)
        self.ada_params_module = AdaLNParams(time_features=time_features,
                                             features=features,
                                             dtype=dtype,
                                             rngs=rngs,
                                             precision=precision,
                                            )
        self.norm1 = nnx.LayerNorm(num_features=features,
                                   use_scale=False,
                                   use_bias=False,
                                   epsilon=norm_epsilon,
                                   rngs=rngs,
                                   dtype=dtype,
                                  )
        self.norm2 = nnx.LayerNorm(num_features=features,
                                   use_scale=False,
                                   use_bias=False,
                                   epsilon=norm_epsilon,
                                   rngs=rngs,
                                   dtype=dtype,
                                  )
        self.attention = RoPEAttention(seq_len=seq_len,
                                       in_dim=features,
                                       heads=num_heads,
                                       dim_head=features//num_heads,
                                       #rope_emb=rope_emb,
                                       max_seq_len=max_seq_len,
                                       base=base,
                                       dtype=dtype,
                                       precision=precision,
                                       use_bias=True,
                                       rngs=rngs
                                      )
        '''
        self.mlp = nnx.Sequential(
            nnx.Linear(in_features=features,
                       out_features=hidden_features,
                       dtype=dtype,
                       precision=precision,
                       rngs=rngs,
                      ),
            nnx.gelu,
            nnx.Linear(in_features=hidden_features,
                       out_features=features,
                       dtype=dtype,
                       precision=precision,
                       rngs=rngs,
                      )
        )
        '''
        self.mlp = Mlp(features=features,
                       hidden_features=hidden_features,
                       dtype=dtype,
                       precision=precision,
                       rngs=rngs,
                      )
        self.use_gating=use_gating

    def __call__(self,x,conditioning):
        scale_mlp,shift_mlp,gate_mlp,scale_attn,shift_attn,gate_attn = jnp.split(
            self.ada_params_module(conditioning),6,axis=-1
        )

        residual = x
        norm_x_attn = self.norm1(x)
        x_attn_modulated = norm_x_attn*(1+scale_attn)+shift_attn
        attn_output = self.attention(x_attn_modulated)

        if self.use_gating:
            x = residual + gate_attn * attn_output
        else:
            x = residual + attn_output

        residual = x
        norm_x_mlp = self.norm2(x)
        x_mlp_modulated = norm_x_mlp * (1+scale_mlp)+shift_mlp
        mlp_output = self.mlp(x_mlp_modulated)

        if self.use_gating:
            x = residual + gate_mlp * mlp_output
        else:
            x = residual + mlp_output
        return x

class DiT(nnx.Module):
    def __init__(self,
                 seq_len:int,
                 output_channels:int=3,
                 patch_size:int=16,
                 emb_features:int=768,
                 num_layers:int=12,
                 num_heads:int=12,
                 max_seq_len:int=4096,
                 base:int = 10000,
                 mlp_ratio:int=4,
                 dropout_rate:float=0.0,
                 dtype:Optional[Dtype]=jnp.float32,
                 precision:PrecisionLike=jax.lax.Precision.HIGH,
                 norm_epsilon:float=1e-5,
                 learn_sigma:bool=False,
                 use_hilbert:bool=False,
                 norm_groups:int=0,
                 activation:Callable=jax.nn.swish,
                 rngs:nnx.Rngs=nnx.Rngs(0),
                ):
        self.patch_embed = PatchEmbedding(patch_size=patch_size,
                                          channels=output_channels,
                                          embedding_dim=emb_features,
                                          rngs=rngs,
                                          dtype=dtype,
                                          precision=precision,
                                         )
        '''
        if use_hilbert:
            pass
        '''
        '''
        self.time_embed = nnx.Sequential(
            FourierEmbedding(time_features=emb_features,rngs=rngs),
            TimeProjection(in_features=emb_features,widen_features=emb_features*mlp_ratio,rngs=rngs),
            nnx.Linear(in_features=emb_features*mlp_ratio,
                       out_features=emb_features,
                       dtype=dtype,
                       precision=precision,
                       rngs=rngs,
                      )
        )
        '''
        self.time_embed = TimeEmbedding(emb_features,mlp_ratio,dtype,precision,rngs)
        self.blocks={
            f'block_{i}': DiTBlock(
                time_features=emb_features,
                seq_len=seq_len,
                features=emb_features,
                num_heads=num_heads,
                max_seq_len=max_seq_len,
                base=base,
                mlp_ratio=mlp_ratio,
                dropout_rate=dropout_rate,
                dtype=dtype,
                precision=precision,
                rngs=rngs,
                norm_epsilon=norm_epsilon,
            ) for i in range(num_layers)
        }

        self.num_layers = num_layers
        self.final_norm = nnx.LayerNorm(num_features=emb_features,
                                        use_scale=True,
                                        use_bias=True,
                                        epsilon=norm_epsilon,
                                        rngs=rngs,
                                        dtype=dtype,
                                       )
        output_dim = patch_size*patch_size*output_channels
        if learn_sigma:
            output_dim *= 2

        self.final_proj = nnx.Linear(
            in_features=emb_features,
            out_features=output_dim,
            dtype=dtype,
            precision=precision,
            kernel_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )
        self.patch_size = patch_size
        self.use_hilbert = use_hilbert
        self.output_channels = output_channels
        self.learn_sigma=learn_sigma

    def __call__(self,x,temb,context=None):
        B,H,W,C = x.shape
        assert H % self.patch_size ==0 and W % self.patch_size == 0 , "Image dimensions must be divisible by patch size"

        H_P = H // self.patch_size
        W_P = W // self.patch_size

        if self.use_hilbert:
            pass
        else:
            patches = self.patch_embed(x) #[B,num_patches,emb_features]
            hilbert_inv_idx = None

        num_patches = patches.shape[1]
        x_seq = patches
        #print(x_seq.shape)

        t_emb = self.time_embed(temb) #[B,emb_features]
        cond_emb = t_emb
        '''
        for block in self.blocks:
            x_seq = block(x_seq,conditioning=cond_emb)
        '''
        for i in range(self.num_layers):
            key = f'block_{i}'
            x_seq = self.blocks[key](x_seq,conditioning=cond_emb)

        x_out = self.final_norm(x_seq) #[B,num_patches,patch_pixels]
        x_out = self.final_proj(x_out)

        if self.use_hilbert:
            pass
        else:
            if self.learn_sigma:
                x_mean,x_logvar = jnp.split(x_out,2,axis=-1)
                x = unpatchify(x_mean,channels=self.output_channels)
                return x
            else:
                x = unpatchify(x_out,channels=self.output_channels)
                return x

