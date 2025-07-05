# this is how i am hoping/wishing the system is used.

"""
    ```python usage.py 5555 6000 7000 127.0.0.1 True Node1```
"""

import numpy as np
from node import Node
import sys
import threading
import time
from simplemlp import PyTorchSimpleNN
import torch
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning) 

def compare_state_dicts(sd1, sd2, rtol=1e-05, atol=1e-08):
    if len(sd1) != len(sd2):
        print(f"State dicts have different number of keys: {len(sd1)} vs {len(sd2)}")
        return False

    for key in sd1:
        if key not in sd2:
            print(f"Key '{key}' found in first state_dict but not in second.")
            return False
        
        tensor1 = sd1[key]
        tensor2 = sd2[key]

        # Check if they are tensors (to avoid issues with non-tensor metadata if any)
        if not (isinstance(tensor1, torch.Tensor) and isinstance(tensor2, torch.Tensor)):
            print(f"Key '{key}' values are not both tensors. Skipping direct comparison.")
            if tensor1 != tensor2: # Fallback for non-tensor (e.g., bool/int metadata)
                print(f"Non-tensor value mismatch for key '{key}': {tensor1} vs {tensor2}")
                return False
            continue

        if not torch.allclose(tensor1, tensor2, rtol=rtol, atol=atol):
            print(f"Mismatch for key '{key}'!")
            print(f"  Node1 value: {tensor1}")
            print(f"  Node2 value: {tensor2}")
            print(f"  Difference (abs): {(tensor1 - tensor2).abs().max().item()}")
            return False
    
    print("All parameters are synchronized (within tolerance).")
    return True


data = np.random.randn(100,100)
node = Node(heartbeat_thread_port=int(sys.argv[1]),router_thread_port=int(sys.argv[2]),data_thread_port=int(sys.argv[3]),introductionNodeIPAddress=sys.argv[4],nodeID=sys.argv[6],isMainNode=sys.argv[5])
node.begin()
time.sleep(10)
model = PyTorchSimpleNN()
print("========")
if sys.argv[6] == "Node1":
    print("ADDING DATA")
    node.add_data(data)
    print("Adding model")
    # torch.save(model.state_dict(),f"Node1.pth")
model = node.add_model(model, framework="pytorch", model_weights=model.state_dict())
torch.save(model.state_dict(),f"{sys.argv[6]}.pth")
print("======")
print(f"Node has {len(node.communication_manager.data_manager.local_partition)} rows of data")
time.sleep(5)
print(f"Comparing Node1 with {sys.argv[6]}")
compare_state_dicts(torch.load("Node1.pth", weights_only=True), torch.load(f"{sys.argv[6]}.pth", weights_only=True))
time.sleep(200)
