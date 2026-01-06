import jax
import jax.numpy as jnp
from flax import nnx
from typing import Any, Optional,Callable,Type
import einops
from flax.typing import Dtype, PrecisionLike
from .embedings1d import Tokenizer,GaussianFourierEmbedding
from .dit import AdaLNParams

class Mlp(nnx.Module):
    def __init__(self,
                 features,
                 hidden_features,
                 dtype=None,
                 precision=None,
                 rngs=None,
                 dropout_rate = 0.,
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

        #due to dropout has rng state which cannot be converted to a numpy array
        '''
        deterministic = True
        if dropout_rate > 0.:
            deterministic = False
        self.drop = nnx.Dropout(dropout_rate,rngs=rngs,deterministic=deterministic)
        '''
        
        
    def __call__(self,x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        #x = self.drop(x)
        return x


class DiTBlock(nnx.Module):
    def __init__(self,
                 time_features:int,
                 seq_len:int,
                 features:int,
                 attn_size:int,
                 num_heads:int,
                 max_seq_len:int=628,
                 mlp_ratio:int=4,
                 dropout_rate:float=0.0,
                 dtype:Optional[Dtype] = None,
                 precision:PrecisionLike = None,
                 rngs:nnx.Rngs = nnx.Rngs(14),
                 norm_epsilon:float=1e-6,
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
        self.attention = nnx.MultiHeadAttention(num_heads=num_heads,
                                           in_features = features,
                                           qkv_features = num_heads*attn_size,
                                           decode=False,
                                           #kernel_init=kernel_init,
                                           #bias_init=bias_init,
                                           rngs=rngs,
                                           dtype=dtype)
        approx_gelu = lambda x: nnx.gelu(x,approximate=True)
 
        self.mlp = Mlp(features=features,
                       hidden_features=hidden_features,
                       dtype=dtype,
                       precision=precision,
                       rngs=rngs,
                       dropout_rate = dropout_rate,
                      )
        
        self.use_gating=use_gating

    def __call__(self,x,conditioning):
        conditioning = nnx.silu(conditioning)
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

class FinalLayer(nnx.Module):
    def __init__(self,
                 time_features:int,
                 emb_features:int,
                 rngs:nnx.Rngs,
                 dtype:jnp.dtype,
                 kernel_init: Callable = nnx.initializers.glorot_uniform(),
                 #kernel_init = nnx.initializers.lecun_normal(),
                 bias_init: Callable = nnx.initializers.zeros_init()):
        self.norm_final = nnx.LayerNorm(num_features=emb_features,
                                        use_scale=False,
                                        use_bias=False,
                                        epsilon=1e-6,
                                        rngs=rngs,
                                        dtype=dtype,
                                       )
        self.adaLN_modulation = nnx.Linear(time_features,
                                            2*emb_features,
                                            use_bias=True,
                                            kernel_init=nnx.initializers.zeros_init(),
                                            bias_init=nnx.initializers.zeros_init(),
                                            dtype=dtype,
                                            rngs=rngs)
        self.linear = nnx.Linear(in_features=emb_features,
                                 out_features=1,
                                 use_bias=True,
                                 kernel_init=kernel_init,
                                 bias_init=bias_init,
                                 dtype=dtype,
                                 rngs=rngs,)
    def __call__(self,x,conditioning):
        if conditioning.ndim == 2:
            conditioning = jnp.expand_dims(conditioning,axis=1)
        conditioning = nnx.silu(conditioning)
        modulation = self.adaLN_modulation(conditioning)
        shift, scale = jnp.split(modulation,2,axis=-1)
        x = x*(1+scale) +shift
        x = self.norm_final(x)
        x = self.linear(x)
        return x


class DiT1D(nnx.Module):
    def __init__(self,
                 seq_len:int,
                 output_channels:int=1,
                 emb_features:int=768,
                 time_embedding_dim:int = 128,
                 num_layers:int=12,
                 num_heads:int=12,
                 attn_size:int=5,
                 #max_seq_len:int=628,
                 mlp_ratio:int=4,
                 dropout_rate:float=0.0,
                 dtype:Optional[Dtype]=jnp.float32,
                 precision:PrecisionLike=jax.lax.Precision.HIGH,
                 norm_epsilon:float=1e-6,
                 learn_sigma:bool=False,
                 norm_groups:int=0,
                 activation:Callable=jax.nn.swish,
                 rngs:nnx.Rngs=nnx.Rngs(0),
                ):
        self.tokenizer = Tokenizer(
            output_dim=emb_features,
            max_sequence_length=seq_len,
            rngs=rngs,
            accumulator="concat",
            learn_pos_embedding=True,
            learn_value_embedding=False,
            dtype=dtype,
            precision=precision    
        )
            
        #self.time_embed = TimeEmbedding(emb_features,mlp_ratio,dtype,precision,rngs)
        self.time_embed = GaussianFourierEmbedding(rngs=rngs,
                                                   output_dim=time_embedding_dim,
                                                   dtype=dtype,
                                                  )
        self.blocks={
            f'block_{i}': DiTBlock(
                time_features=time_embedding_dim,
                seq_len=seq_len,
                features=emb_features,
                num_heads=num_heads,
                attn_size=attn_size,
                max_seq_len=seq_len,
                mlp_ratio=mlp_ratio,
                dropout_rate=dropout_rate,
                dtype=dtype,
                precision=precision,
                rngs=rngs,
                norm_epsilon=norm_epsilon,
            ) for i in range(num_layers)
        }

        self.final_layer = FinalLayer(time_embedding_dim,emb_features,rngs,dtype)
        self.num_layers = num_layers
        self.emb_features = emb_features
        self.output_channels = output_channels
        

    def __call__(self,x,temb,context=None):
        x_seq = self.tokenizer(x)
        t_emb = self.time_embed(temb) #[B,emb_features]
        cond_emb = t_emb
        for i in range(self.num_layers):
            key = f'block_{i}'
            x_seq = self.blocks[key](x_seq,conditioning=cond_emb)
        x_out = self.final_layer(x_seq,cond_emb)
        return x_out