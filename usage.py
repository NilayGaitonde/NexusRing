# this is how i am hoping/wishing the system is used.

"""
    ```python usage.py 5555 6000 7000 127.0.0.1 Node1```
"""

import numpy as np
from node import Node
import sys
import threading
import time
from simplemlp import MyCustomPyTorchModel


data = np.random.randn(100,100)
node = Node(heartbeat_thread_port=int(sys.argv[1]),router_thread_port=int(sys.argv[2]),data_thread_port=int(sys.argv[3]),introductionNodeIPAddress=sys.argv[4],nodeID=sys.argv[5])
node.begin()
time.sleep(10)
if sys.argv[5] == "Node1":
    print("ADDING DATA")
    node.add_data(data)
print(f"Node has {len(node.communication_manager.data_manager.local_partition)} rows of data")
time.sleep(100)