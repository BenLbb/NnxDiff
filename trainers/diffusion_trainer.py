import orbax.checkpoint as ocp
from flax.nnx.training.optimizer import Optimizer
from orbax.checkpoint import PyTreeCheckpointHandler,JsonCheckpointHandler
from ..predictors import DiffusionPredictionTransform,EpsilonPredictionTransform
from ..schedulers import NoiseScheduler
import optax
from flax import nnx
import os
import jax.numpy as jnp
import time
import tqdm
import jax
from typing import Dict, Callable, Sequence, Any, Union, Tuple

    
class DiffusionTraniner:
    def __init__(self,
                 model:nnx.Module,
                 #optimizer:type[nnxopt.optimizer],
                 optimizer:optax.GradientTransformation,
                 noise_schedule:NoiseScheduler,
                 rngs:nnx.Rngs,
                 image_size:int=64,
                 unconditional_prob:float=0.2,
                 train_state:nnx.state=None,
                 name:str="Diffusion",
                 load_from_checkpoint:bool= False,
                 checkpoint_suffix:str="",
                 model_output_transform:DiffusionPredictionTransform=EpsilonPredictionTransform(),
                 loss_fn=optax.l2_loss,
                 ema_decay:float=0.999,
                 wandb_config:Dict[str,Any]=None
                ):
        self.model = model #model and self.model with change with eachother
        self.graphdef,_  = nnx.split(model)
        self.noise_schedule = noise_schedule
        self.name = name
        self.model_output_transform = model_output_transform
        self.loss_fn = loss_fn
        self.image_size = image_size
        self.unconditional_prob = unconditional_prob
        #self.optimizer = optimizer # store ema_para
        self.ema_decay = ema_decay
        self.wrt = nnx.Param
        self.wandb = None

        if wandb_config is not None:
            import wandb
            self.wandb = wandb.init(resume='allow',**wandb_config) #resume from stopped
            self.wandb.define_metric("train/step")
            self.wandb.define_metric("train/epoch")
            
            self.wandb.define_metric("train/loss", step_metric="train/step")
            
            self.wandb.define_metric("train/epoch_time", step_metric="train/epoch")
            self.wandb.define_metric("train/avg_time_per_step", step_metric="train/epoch")
            self.wandb.define_metric("train/avg_loss", step_metric="train/epoch")
            self.wandb.define_metric("train/best_loss", step_metric="train/epoch")

        #checkpointer = orbax.checkpoint.PyTreeCheckpointer()
        #cppath = ocp.test_utils.erase_and_create_empty(self.checkpoint_path()+checkpoint_suffix)
        options = ocp.CheckpointManagerOptions(max_to_keep=4,create=True)
        self.mngr = ocp.CheckpointManager(
            self.checkpoint_path()+checkpoint_suffix,
            options=options,
            item_names=('state','best_state','best_loss'),
            item_handlers={
                'state': PyTreeCheckpointHandler(),
                'best_state': PyTreeCheckpointHandler(),
                'best_loss': JsonCheckpointHandler(),
            }
        )

        if load_from_checkpoint:
            latest_epoch, old_state, old_best_state = self.load()
        else:
            latest_epoch, old_state, old_best_state = 0, None, None

        self.latest_epoch = latest_epoch

       
        """
        train_state,best_state : nnx.state(model)
        state: nnx.state(model,nnx.Param)
        """
        
        if train_state == None:
            if old_state == None:
                self.state = nnx.state(self.model,self.wrt)
                #self.state = nnx.state(self.model)
                self.optimizer = Optimizer(self.model,optimizer)
                #self.best_state = self.state
                self.best_state = nnx.state(self.model)
                self.best_loss = jnp.array([1e9])
            else:
                #nnx.update(self.model,old_state)
                self.optimizer = Optimizer(self.model,optimizer) # temperal object dont change with original one
                self.state = old_state
                self.best_state = old_best_state
                #self.best_loss = jnp.array([1e9])
        else:
            #nnx.update(self.model,train_state)
            self.model = nnx.merge(self.graphdef,train_state)
            self.optimizer = Optimizer(self.model,optimizer)
            self.state = nnx.state(self.model,self.wrt)
            self.best_state = train_state
            self.best_loss = jnp.array([1e9])

    def checkpoint_path(self):
        experiment_name = self.name
        path = os.path.join(os.path.abspath('./checkpoints'), experiment_name)
        if not os.path.exists(path):
            os.makedirs(path)
        return path

    def load(self):
        """
        state: nnx.state(model,nn.Param)
        best_state: nnx.state(model)
        """
        step = self.mngr.latest_epoch()
        print("Loading model from checkpoint", step)
        ckpt = self.mngr.restore(step)
        #state = ckpt.state
        best_state = ckpt.best_state
        self.best_loss = ckpt.best_loss
        print(f"Loaded model from checkpoint at step {step}", ckpt['best_loss'])
        self.model =  nnx.merge(self.graphdef, best_state)
        state = nnx.state(self.model,self.wrt)
        return step, state,best_state

    def save(self,epoch=0):
        print(f"Saving model at epoch {epoch}")
        #_,save_state = nnx.split(self.model)
        self.mngr.save(
            epoch,
            args=ocp.args.Composite(
                state=ocp.args.PyTreeSave(self.best_state),
                best_state=ocp.args.PyTreeSave(self.best_state),
                best_loss=ocp.args.JsonSave(self.best_loss.tolist())
            )
        )
    
    def apply_ema(self,decay:float=0.999):
        model_state = nnx.state(self.model,self.wrt)
        new_state = jax.tree_util.tree_map(
            lambda ema,param:decay*ema+(1-decay)*param,
            self.state,
            model_state,
        )
        self.state = new_state
        nnx.update(self.model,self.state)
        
    
    def _define_train_step(self):
        noise_schedule = self.noise_schedule
        model_output_transform = self.model_output_transform #!!!!!
        loss_fn = self.loss_fn
        
        @nnx.jit
        def train_step(model,optimizer,rngs,images):
            noise_level = noise_schedule.generate_timesteps(images.shape[0],rngs)
            noise:jax.Array = jax.random.normal(rngs(), shape=images.shape)
            
            rates = noise_schedule.get_rates(noise_level)
            '''
            print(images.shape)
            print(noise.shape)
            signal_rate, noise_rate = rates
            print(noise_rate.shape)
            '''
            noisy_images, c_in, expected_output = model_output_transform.forward_diffusion(images, noise, rates)
            #print(f"noise_shape={noisy_images.shape}")
            def model_loss(model):
                preds = model(*noise_schedule.transform_inputs(noisy_images*c_in, noise_level))
                preds = model_output_transform.pred_transform(noisy_images, preds, rates)
                nloss = loss_fn(preds, expected_output)
                nloss *= noise_schedule.get_weights(noise_level)
                loss = jnp.mean(nloss)
                #loss = nloss
                return loss
            grad_fn = nnx.value_and_grad(model_loss)
            loss,grads = grad_fn(model)
            optimizer.update(grads)
            self.apply_ema(self.ema_decay)
            state = nnx.state(model,self.wrt)
            return state,loss
        return train_step

    def _define_validation_step(self):
        noise_schedule = self.noise_schedule
        model_output_transform = self.model_output_transform #!!!!!
        loss_fn = self.loss_fn

        
    def fit(self, data, steps_per_epoch, epochs,rngs,generator=None):
        '''
        is_generator:whether generator data from customed generator 
        '''
        if generator is None:
            data = iter(data)
        train_step = self._define_train_step()
        #optimizer = self.optimizer
        current_step = self.latest_epoch*steps_per_epoch
        
        for epoch in range(self.latest_epoch,self.latest_epoch + epochs):
            current_epoch = self.latest_epoch + epoch + 1
            print(f"\nEpoch {current_epoch}/{epochs}")
            start_time = time.time()
            epoch_loss = 0
            with tqdm.tqdm(total=steps_per_epoch, desc=f'\t\tEpoch {current_epoch}', ncols=100, unit='step') as pbar:
                for i in range(steps_per_epoch):
                    if generator is None:
                        batch = next(data)
                    else:
                        batch = generator(rngs=rngs)
                    
                    state, loss = train_step(self.model,self.optimizer, rngs,batch)
                    epoch_loss += loss
                    current_step += 1
                    if i % 100 == 0:
                        pbar.set_postfix(loss=f'{loss:.4f}')
                        pbar.update(100)
                        if self.wandb is not None:
                            self.wandb.log({
                                "train/step":current_step,
                                "train/loss":loss
                            },step=current_step)
            end_time = time.time()
            self.state = state
            total_time = end_time - start_time
            avg_time_per_step = total_time / steps_per_epoch
            avg_loss = epoch_loss / steps_per_epoch
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.best_state = nnx.state(self.model) 
                self.save(current_epoch)
            print(f"\n\tEpoch {current_epoch} completed. Avg Loss: {avg_loss}, Time: {total_time:.2f}s, Best Loss: {self.best_loss}")
            if self.wandb is not None:
                self.wandb.log({
                    "train/epoch_time": total_time,
                    "train/avg_time_per_step": avg_time_per_step,
                    "train/avg_loss": avg_loss,
                    "train/best_loss": self.best_loss,
                    "train/epoch": current_epoch,
                    }, step=current_step)
        self.save(epochs)
        self.latest_epoch = self.latest_epoch + epochs
        return self.model