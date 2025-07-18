"""
The ModelManager class will be used for all the Model related activities like:
- finding and loading the Model on the GPU.
- Adding the model to the context class
- Getting/Setting any model parameters 
- Applying the new gradients that have come
The ModelManager class *will not* implement/force a forward or backward pass on the user. It will simply provide the Model interface to the internal functions.
"""
from typing import Literal, get_args, Any, Union
import numpy as np
import io
from data_sharing_pb2 import Data
import pickle
import threading
_FRAMEWORKS = Literal["pytorch","tensorflow","mlx","jax"]

class ModelManager:
    def __init__(self,framework:_FRAMEWORKS,model:Any=None,model_weights:Any=None,optimizer:Any=None,criterion:Any=None):
        options = get_args(_FRAMEWORKS)
        assert framework in options, f"'{framework}' is not in {options}"
        self.framework = framework.lower()
        self.model = model if model is not None else ""
        self.device=""
        self.init_weights = threading.Event()
    
    def find_gpus(self) -> bool:
        """
        Checks if a GPU device is available for the specified framework.
        Returns:
            bool: True if a GPU is available, False otherwise.
        """
        if self.framework == "pytorch":
            import torch
            if torch.cuda.is_available():
                print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
                self.device = torch.device("cuda")
                return True
            elif torch.backends.mps.is_available():
                print("Using Apple Silicon GPU (MPS backend)")
                self.device= torch.device("mps")
                return True
            else:
                return False
        elif self.framework == "tensorflow":
            import tensorflow as tf
            return len(tf.config.list_physical_devices('GPU'))+len(tf.config.list_physical_devices("TPU")) > 0
        elif self.framework == "mlx":
            return True
        elif self.framework == "jax":
            from jax.lib import xla_bridge
            return [x for x in xla_bridge.get_backend().devices() if x.device_kind != "CPU"] > 0 
        else:
            raise ValueError(f"Unsupported framework: {self.framework}")
    
    def load_model(self, model_path: Union[str, Any], model_weights: Any = None,force_device:str="cpu") -> None:

        """
        Loads the model into the ModelManager.
        - model_path (str or Any): The path to the model file or the model object itself.
        - model_weights (Any, optional): The weights of the model. If None, the model's state_dict will be used.
        - force_model (str, optional): Force the model to be loaded on a specific device (e.g., 'cpu', 'cuda', 'mps'). Defaults to 'cpu'.
        """
        # Check GPU availability
        gpu_available = self.find_gpus()
        
        if self.framework == "pytorch":
            import torch
            if not isinstance(model_path, str):
                self.model = model_path
            else:
                self.model = torch.load(model_path)
                
        elif self.framework == "tensorflow":
            import tensorflow as tf
            if not isinstance(model_path, str):
                self.model = model_path
            else:
                self.model = tf.keras.models.load_model(model_path)
            
                
        elif self.framework == "jax":
            import jax
            import pickle
            if not isinstance(model_path, str):
                # Assume model_path is a tuple of (apply_fn, params)
                self.model = model_path
            else:
                # Load from file - expects pickled (apply_fn, params) tuple
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
            
            # If model_weights provided separately, update params
            if model_weights is not None:
                if isinstance(self.model, tuple):
                    apply_fn, _ = self.model
                    self.model = (apply_fn, model_weights)
                else:
                    # If only apply_fn was loaded, combine with weights
                    self.model = (self.model, model_weights)
                    
        elif self.framework == "mlx":
            import mlx.core as mx
            import mlx.nn as nn
            import pickle
            
            if not isinstance(model_path, str):
                self.model = model_path
            else:
                # MLX models are typically saved as .npz files for weights
                if model_path.endswith('.npz'):
                    # Load weights only - assumes model architecture is provided separately
                    weights = mx.load(model_path)
                    if model_weights is not None:
                        # model_weights should be the model architecture in this case
                        self.model = model_weights
                        # Load the weights into the model
                        self.model.load_weights(list(weights.values()))
                    else:
                        raise ValueError("For .npz files, model architecture must be provided as model_weights")
                else:
                    # Load pickled model object
                    with open(model_path, 'rb') as f:
                        self.model = pickle.load(f)
            
            # Handle separate weights for MLX
            if model_weights is not None and not model_path.endswith('.npz'):
                if hasattr(self.model, 'load_weights'):
                    self.model.load_weights(model_weights)
                else:
                    # Manual weight assignment
                    for name, param in model_weights.items():
                        setattr(self.model, name, param)
            
        else:
            raise ValueError(f"Unsupported framework: {self.framework}")

    def get_model_parameters(self):
        if self.model is None:
            raise RuntimeError("Model is not loaded. Please load a model before getting parameters.")
        if self.framework == 'pytorch':
            import torch
            return self.model.state_dict()
        elif self.framework == 'tensorflow':
            return self.model.get_weights()
    
    def set_model_paramaters(self, params: dict):
        if self.model is None:
            raise RuntimeError("Model is not loaded. Please load a model before setting parameters.")
        if self.framework == 'pytorch':
            import torch
            self.model.load_state_dict(params)
        elif self.framework == 'tensorflow':
            import tensorflow as tf
            self.model.set_weights(params)
        else:
            raise ValueError(f"Setting parameters not implemented for framework: {self.framework}")

    def apply_gradients(self,gradients:dict):
        if self.model is None:
            raise RuntimeError("Model is not loaded. Please load a model before getting gradients.")
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not set. Please set an optimizer before getting gradients.")

        if self.framework == "pytorch":
            import torch
            for name, grad in gradients.items():
                param = next((p for n, p in self.model.named_parameters() if n == name), None)
                if param is not None:
                    # PyTorch accumulates gradients, so ensure they are zeroed before adding
                    # This method *adds* the received gradients to param.grad
                    if param.grad is None:
                        param.grad = torch.from_numpy(grad).float()
                    else:
                        param.grad += torch.from_numpy(grad).float()
                else:
                    print(f"Warning: Parameter {name} not found in PyTorch model.")
            self.optimizer.step() # Perform optimizer step
            self.optimizer.zero_grad() # Clear gradients after step
        
        elif self.framework == 'tensorflow':
            import tensorflow as tf
            grads_and_vars = []
            for var in self.model.trainable_variables:
                grad_np = gradients.get(var.name)
                if grad_np is not None:
                    grads_and_vars.append((tf.convert_to_tensor(grad_np, dtype=tf.float32), var))
                else:
                    print(f"Warning: Gradient for variable {var.name} not found in received dict.")
            
            self.optimizer.apply_gradients(grads_and_vars)

    def get_weight_shapes(self):
        state_dict = self.model.state_dict()
        return {name: param.cpu().numpy().shape for name, param in state_dict.items()}

    def get_device(self) -> str:
        """
        Returns the device being used by the model manager.
        Returns:
            str: The device name (e.g., 'cuda', 'cpu', 'mps').
        """
        return str(self.device) if self.device else "No device set"

    def __repr__(self):
        return f"ModelManager(framework={self.framework}, model={self.model}, device={self.device})"
    
    def process_weights_from_node(self,sender_identity:str, model_info_proto:Data):
        """
        Placeholder for processing weights received from other nodes.
        Args:
            sender_identity (str): The identity of the node sending the weights.
            model_info_proto (Data): The protobuf message containing model information and weights.
        """
        # weight_shapes = self.get_weight_shapes()
        if sender_identity != model_info_proto.nodeUuid:
            raise RuntimeError(f"Sender ID {model_info_proto.nodeUuid} does not match expected source ID {sender_identity}. Ignoring data.")
        serialised_state_buffer = model_info_proto.model_state_dict
        if self.framework.lower() == "pytorch":
            import torch
            buffer = io.BytesIO(serialised_state_buffer)
            received_state_dict = torch.load(buffer)
            self.set_model_paramaters(received_state_dict)
        else:
            deserialized_tf_weights = pickle.loads(serialised_state_buffer)
            self.set_model_paramaters(deserialized_tf_weights)
        # for row_proto in model_info_proto.model_info:
        #     # print(row_proto.model_parameter_names,"\t",len(row_proto.model_parameter_values),type(row_proto.model_parameter_values))
        #     name_shape = weight_shapes.get(row_proto.model_parameter_names)
        #     np_val = np.array(row_proto.model_parameter_values).reshape(name_shape)
        #     state_dict[row_proto.model_parameter_names] = np_val

        # self.set_model_paramaters(state_dict)
        return self.model
if __name__=="__main__":
    from simplemlp import PyTorchSimpleNN
    import torch
    from torch import nn
    hello = PyTorchSimpleNN()
    for name, param in hello.named_parameters():
        print(f"Parameter {name} has shape {param.shape}")
    # mm = ModelManager(framework="pytorch")
    # mm.load_model(hello)
    # optimizer = torch.optim.Adam(hello.parameters(), lr=0.001)
    # criterion = nn.MSELoss()
    # input_data_np = np.random.rand(64, 10).astype(np.float32) # Batch size 64, input dim 10
    # target_data_np = np.random.rand(64, 1).astype(np.float32)
    # # implement a simple forward and backward pass
    # input_data = torch.from_numpy(input_data_np).float().to(mm.get_device())
    # target_data = torch.from_numpy(target_data_np).float().to(mm.get_device())
    # hello.train()  # Set model to training mode
    # output = hello(input_data)
    # print(f"PyTorch Forward pass output shape: {output.shape}")
    # loss = criterion(output, target_data)
    # print(f"PyTorch Loss: {loss.item()}")