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

def find_similar():
    node1 = PyTorchSimpleNN()
    node1.load_state_dict(torch.load("Node1.pth",weights_only=True))
    node2 = PyTorchSimpleNN()
    node2.load_state_dict(torch.load("Node2.pth",weights_only=True))
    print(f"fc1.weight: {np.unique(np.array(node1.fc1.weight == node2.fc1.weight))[0]}\t{torch.allclose(node1.fc1.weight,node2.fc1.weight,1e-5,1e-8)}")
    print(f"fc1.bias: {np.unique(np.array(node1.fc1.bias == node2.fc1.bias))[0]}\t{torch.allclose(node1.fc1.bias,node2.fc1.bias,1e-5,1e-8)}")
    print(f"fc2.weight: {np.unique(np.array(node1.fc2.weight == node2.fc2.weight))[0]}\t{torch.allclose(node1.fc2.weight,node2.fc2.weight,1e-5,1e-8)}")
    print(f"fc2.bias: {np.unique(np.array(node1.fc2.bias == node2.fc2.bias))[0]}\t{torch.allclose(node1.fc2.bias,node2.fc2.bias,1e-5,1e-8)}")


data = np.random.randn(100,100)
node = Node(heartbeat_thread_port=int(sys.argv[1]),router_thread_port=int(sys.argv[2]),data_thread_port=int(sys.argv[3]),introductionNodeIPAddress=sys.argv[4],nodeID=sys.argv[6],isMainNode=sys.argv[5])
node.begin()
time.sleep(10)
model = PyTorchSimpleNN()
if sys.argv[6] == "Node1":
    print("ADDING DATA")
    node.add_data(data)
    print("Adding model")
    # torch.save(model.state_dict(),f"Node1.pth")
model = node.add_model(model, framework="pytorch", model_weights=model.state_dict())
torch.save(model.state_dict(),f"{sys.argv[6]}.pth")
print(f"Node has {len(node.communication_manager.data_manager.local_partition)} rows of data")
time.sleep(5)
find_similar()
time.sleep(100)
