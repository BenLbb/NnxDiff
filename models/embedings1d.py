import jax
import jax.numpy as jnp
from flax import nnx
from typing import Optional, Callable, Union, Tuple
import math
from flax.typing import Dtype, PrecisionLike

class Tokenizer(nnx.Module):
    def __init__(
        self,
        output_dim:int,
        max_sequence_length: int,
        rngs: nnx.Rngs,
        accumulator: Optional[Union[Callable, str]] = "concat",
        learn_pos_embedding: bool = True,
        learn_value_embedding: bool = False,
        dtype: Dtype = jnp.float32,
        precision:PrecisionLike=jax.lax.Precision.HIGH,
    ):
        self.max_sequence_length = max_sequence_length
        self.output_dim = output_dim
        self.accumulator=accumulator
        self.learn_pos_embedding = learn_pos_embedding
        self.learn_value_embedding = learn_value_embedding
        self.dtype = dtype

        # Initialize embeddings
        output_dim1, output_dim2 = self.distribute_output_dim()
        # Node embedding (ID embedding)
        self.pos_embedding = nnx.Embed(
            num_embeddings=max_sequence_length,
            features=output_dim1,
            embedding_init=nnx.initializers.orthogonal(scale=0.5),
            dtype=dtype,
            rngs=rngs,
        )
        # Value embedding
        self.value_embedding = None  # Will be created dynamically

    def __call__(self,data:jax.Array)->jax.Array:
        B, T, _ = data.shape  # B, T, 1
        data_id = jnp.arange(T).reshape(-1,T,1)
        data_id, data = jnp.broadcast_arrays(data_id, data)
        output_dim1, output_dim2 = self.distribute_output_dim()
        id_embedding = self._pos_embedding(data_id, output_dim1)
        data_embedding = self._value_embedding(data, output_dim2)
        tokens = self.accummulate(id_embedding, data_embedding)
        return tokens.reshape(B, T, self.output_dim).astype(self.dtype)
        
    def distribute_output_dim(self) -> Tuple[int, int]:
        if self.accumulator == "concat":
            output_dim1 = self.output_dim // 2
            output_dim2 = self.output_dim - output_dim1
            return output_dim1, output_dim2
        elif self.accumulator == "add":
            return self.output_dim, self.output_dim
        elif self.accumulator == "prod":
            return self.output_dim, self.output_dim
        else:
            raise ValueError(f"Unknown accumulator: {self.accumulator}")

    def accummulate(self, id_embedding: jax.Array, data_embedding: jax.Array) -> jax.Array:
        if self.accumulator == "concat":
            out = jnp.concatenate([id_embedding, data_embedding], axis=-1)
        elif self.accumulator == "add":
            out = id_embedding + data_embedding
        elif self.accumulator == "prod":
            out = id_embedding * data_embedding
        else:
            raise ValueError(f"Unknown accumulator: {self.accumulator}")
        return out.astype(self.dtype)

    def _value_embedding(self, value: jax.Array, output_dim: int) -> jax.Array:
        # B, T, 1 -> B, T, D
        out = jnp.repeat(value, output_dim, axis=-1)
        if self.learn_value_embedding:
            out = jax.lax.stop_gradient(out)
        return out.astype(self.dtype)


    def _pos_embedding(self, pos: jax.Array, output_dim: int) -> jax.Array:
        # B, T, 1 -> B, T, D
        out = self.pos_embedding(pos).reshape(-1,pos.shape[-2],output_dim)
        if self.learn_pos_embedding:
            out = jax.lax.stop_gradient(out)
        return out.astype(self.dtype)

class GaussianFourierEmbedding(nnx.Module):
    def __init__(
        self,
        rngs:nnx.Rngs,
        output_dim: int = 128,
        learnable: bool = False,
        dtype: jnp.dtype = jnp.float32,
        name: Optional[str] = None,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.learnable = learnable
        self.dtype = dtype

        half_dim = self.output_dim // 2 + 1
        self.projection = nnx.Linear(
            in_features=1,
            out_features=half_dim,
            use_bias=False,
            rngs=rngs,
            kernel_init=nnx.initializers.normal(stddev=1.0),
            dtype=dtype)

    def __call__(self, inputs: jax.Array) -> jax.Array:
        if inputs.ndim == 1:
            inputs = jax.lax.convert_element_type(inputs[...,None],jnp.float32)
        cos_term = jnp.cos(2 * jnp.pi * self.projection(inputs))
        sin_term = jnp.sin(2 * jnp.pi * self.projection(inputs))
        out = jnp.concatenate([cos_term, sin_term], axis=-1)
        out = out[..., : self.output_dim]
        if not self.learnable:
            out = jax.lax.stop_gradient(out)
        return out.astype(self.dtype)