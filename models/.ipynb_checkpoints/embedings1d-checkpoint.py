import jax
import jax.numpy as jnp
from flax import nnx
from typing import Optional, Callable, Union, Tuple
import math

class Tokenizer(nnx.Module):
    def __init__(
        self,
        output_dim: int,
        #sequence_length:int,
        max_sequence_length: int,
        rngs: nnx.Rngs,
        accummulator: Optional[Union[Callable, str]] = "concat",
        distributor: Optional[Callable] = None,
        learn_pos_embedding: bool = True,
        learn_value_embedding: bool = False,
        dtype: jnp.dtype = jnp.float32,
        precision:Any=jax.lax.Precision.HIGH,
        name: str | None = None,
    ):
        self.max_sequence_length = max_sequence_length
        self.output_dim = output_dim
        self.distributor = distributor
        self.accummulator = accummulator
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

    def __call__(self, data: jax.Array) -> jax.Array:
        '''
        input:
            data:B,T,1
        output:
            data_processed and position embeding: B,T,output_dim
        '''
        B, T, _ = data.shape  # B, T, 1
        #data_id = data_id.astype(jnp.int32).reshape(-1, T, 1)  # T/B, T -> B, T
        data_id = jnp.arange(T,dtype=dtype).reshape(-1,T,1)
        data_id, data = jnp.broadcast_arrays(data_id, data)
        output_dim1, output_dim2 = self.distribute_output_dim()
        # Apply node embedding (ID embedding)
        id_embedding = self._pos_embedding(data_id, output_dim1)
        # Apply value embedding
        data_embedding = self._value_embedding(data, output_dim2)
        # Accumulate embeddings
        tokens = self.accummulate(id_embedding, data_embedding)
        return tokens.reshape(B, T, self.output_dim).astype(self.dtype)
    
    def distribute_output_dim(self) -> Tuple[int, int]:
        if callable(self.distributor):
            return self.distributor(self.output_dim)
        else:
            if self.accummulator == "concat":
                output_dim1 = self.output_dim // 2
                output_dim2 = self.output_dim - output_dim1
                return output_dim1, output_dim2
            elif self.accummulator == "add":
                return self.output_dim, self.output_dim
            elif self.accummulator == "prod":
                return self.output_dim, self.output_dim
            else:
                raise ValueError(f"Unknown accumulator: {self.accummulator}")
    
    def accummulate(self, id_embedding: jax.Array, data_embedding: jax.Array) -> jax.Array:
        if self.accummulator == "concat":
            out = jnp.concatenate([id_embedding, data_embedding], axis=-1)
        elif self.accummulator == "add":
            out = id_embedding + data_embedding
        elif self.accummulator == "prod":
            out = id_embedding * data_embedding
        else:
            if callable(self.accummulator):
                out = self.accummulator(id_embedding, data_embedding)
            else:
                raise ValueError(f"Unknown accumulator: {self.accummulator}")
        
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