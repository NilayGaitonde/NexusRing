"""
The ModelManager class will be used for all the Model related activities like finding GPUs, putting the data on the GPU executing the forward and backward pass.

"""
from typing import Literal, get_args, Any, Union
import numpy as np
_FRAMEWORKS = Literal["pytorch","tensorflow","mlx","jax"]

class ModelManager:
    def __init__(self,framework:_FRAMEWORKS,model:Any=None,model_weights:Any=None,optimizer:Any=None,criterion:Any=None):
        options = get_args(_FRAMEWORKS)
        assert framework in options, f"'{framework}' is not in {options}"
        self.framework = framework
        self.model = model if model is not None else ""
        self.model_weights = model_weights if model_weights is not None else ""
        self.optimizer = optimizer if optimizer is not None else None
        self.criterion = criterion if criterion is not None else None
        self.device=""
    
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
    
    def load_model(self, model_path: Union[str, Any], model_weights: Any = None) -> None:

        """
        Loads the model into the ModelManager.
        - model_path (str or Any): The path to the model file or the model object itself.
        - model_weights (Any, optional): The weights of the model. If None, the model's state_dict will be used.
        """
        # Check GPU availability
        gpu_available = self.find_gpus()
        
        if self.framework == "pytorch":
            import torch
            if not isinstance(model_path, str):
                self.model = model_path
            else:
                self.model = torch.load(model_path)
            
            # Move to GPU if available
            if gpu_available:
                self.model = self.model.to(self.device)
                
        elif self.framework == "tensorflow":
            import tensorflow as tf
            if not isinstance(model_path, str):
                self.model = model_path
            else:
                self.model = tf.keras.models.load_model(model_path)
            
            # TensorFlow automatically uses GPU if available, but we can verify
            if gpu_available:
                # Ensure TensorFlow sees GPUs
                gpus = tf.config.experimental.list_physical_devices('GPU')
                if gpus:
                    try:
                        # Enable memory growth to avoid allocating all GPU memory
                        for gpu in gpus:
                            tf.config.experimental.set_memory_growth(gpu, True)
                    except RuntimeError:
                        # Memory growth must be set before GPUs have been initialized
                        pass
                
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
            
            # JAX GPU handling - move parameters to GPU if available
            if gpu_available:
                if isinstance(self.model, tuple):
                    apply_fn, params = self.model
                    # Move parameters to GPU using jax.device_put
                    gpu_params = jax.device_put(params, jax.devices('gpu')[0])
                    self.model = (apply_fn, gpu_params)
                    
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
        self.optimizer = getattr(self.model, 'optimizer', None)
        self.criterion = getattr(self.model, 'criterion', None)
    
    def forward(self,x:np.ndarray) -> np.ndarray:
        """
        Forward pass through the model. Optional and should be used only if a model doesn't have its own forward function
        - x: Input data for the model.
        Returns:
            Output of the model after the forward pass.
        """
        if self.framework == "pytorch":
            import torch
            self.model = self.model.to(self.device)
            if isinstance(x, torch.Tensor):
                return self.model(x.to(self.device))
            else:
                return self.model(torch.tensor(x).to(self.device))
        
        elif self.framework == "tensorflow":
            import tensorflow as tf
            if isinstance(x, tf.Tensor):
                x = x if x.device.endswith('GPU:0') else tf.convert_to_tensor(x)
                return self.model(x)
            else:
                return self.model(tf.convert_to_tensor(x))
        
        elif self.framework == "jax":
            apply_fn, params = self.model
            return apply_fn(params, x)
        
        elif self.framework == "mlx":
            # MLX uses a similar interface to PyTorch
            import mlx.core as mx
            if isinstance(x, mx.Tensor):
                x = x.to(self.model.device)
            return self.model(x)
        
        else:
            raise ValueError(f"Unsupported framework: {self.framework}")

    def backward(self, input_data: np.ndarray, target_data: np.ndarray) -> dict:
        if self.model=="":
            raise RuntimeError("Model is not loaded. Please load a model before calling backward.")
        if self.optimizer is None and not hasattr(self.model, 'optimizer'):
            raise RuntimeError("Optimizer is not set. Please set an optimizer before calling backward.")
        if self.criterion is None and not hasattr(self.model, 'criterion'):
            raise RuntimeError("Loss function is not set. Please set a loss function before calling backward.")
        gradients_dict={}
        if self.framework == 'pytorch':
            import torch
            self.optimizer.zero_grad() # Clear previous gradients
            input_tensor = torch.from_numpy(input_data).float().to(self.device)
            target_tensor = torch.from_numpy(target_data).float().to(self.device)

            predictions = self.model(input_tensor)
            loss = self.criterion(predictions, target_tensor)
            loss.backward() # Compute gradients
            print(f"PyTorch Loss: {loss.item()}")
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    # Move gradient to CPU and convert to NumPy for serialization
                    gradients_dict[name] = param.grad.cpu().numpy()
            return gradients_dict

        elif self.framework == 'tensorflow':
            import tensorflow as tf
            input_tensor = tf.convert_to_tensor(input_data, dtype=tf.float32)
            target_tensor = tf.convert_to_tensor(target_data, dtype=tf.float32)

            with tf.GradientTape() as tape:
                predictions = self.model(input_tensor, training=True)
                loss = self.criterion(target_tensor, predictions) # TF loss functions often take (y_true, y_pred)

            # Compute gradients with respect to all trainable variables
            tf_gradients = tape.gradient(loss, self.model.trainable_variables)

            for var, grad in zip(self.model.trainable_variables, tf_gradients):
                if grad is not None:
                    # TF tensors can often be converted directly to NumPy
                    gradients_dict[var.name] = grad.numpy()
            return gradients_dict



if __name__=="__main__":
    from simplemlp import PyTorchSimpleNN
    import torch
    from torch import nn
    hello = PyTorchSimpleNN()
    mm = ModelManager(framework="pytorch")
    mm.load_model(hello)
    mm.optimizer = torch.optim.Adam(hello.parameters(), lr=0.001)
    mm.criterion = nn.MSELoss()
    input_data_np = np.random.rand(64, 10).astype(np.float32) # Batch size 64, input dim 10
    target_data_np = np.random.rand(64, 1).astype(np.float32)
    output = mm.forward(input_data_np)
    print(f"PyTorch Forward pass output shape: {output.shape}")
    gradients = mm.backward(input_data_np, target_data_np)
    print(f"PyTorch Gradients received (first param): {list(gradients.keys())[0]}, shape: {gradients[list(gradients.keys())[0]].shape}")