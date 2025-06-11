# this is how i am hoping/wishing the system is used.

"""
    ```python node_checker.py 5555 6000 127.0.0.1 Node1```
"""

from node_checker import Node, DataManager
import numpy as np
import sys

data = np.random.randn(100,100)
print("Hi",sys.argv[4])
node = Node(heartbeat_thread_port=int(sys.argv[1]),router_thread_port=int(sys.argv[2]),introductionNodeIPAddress=sys.argv[3],nodeID=sys.argv[4])
if sys.argv[4] == "Node1":
    print("ADDING DATA")
    node.data_manager.add_data(data)
node.discovery()