# this is how i am hoping/wishing the system is used.

"""
    ```python usage.py 5555 6000 7000 127.0.0.1 Node1```
"""

import numpy as np
from node import Node
import sys
import threading
import time
data = np.random.randn(100,100)
print("Hi",sys.argv[5])
print(f"DEBUG: sys.argv[5] value is '{sys.argv[5]}'") # <-- Add this line
print(f"DEBUG: Type of sys.argv[5] is {type(sys.argv[5])}") # <-- Add this line
print(f"DEBUG: Comparison result: {sys.argv[5] == 'Node1'}") # <-- Add this line
node = Node(heartbeat_thread_port=int(sys.argv[1]),router_thread_port=int(sys.argv[2]),data_thread_port=int(sys.argv[3]),introductionNodeIPAddress=sys.argv[4],nodeID=sys.argv[5])
discovery_thread = threading.Thread(target=node.discovery)
discovery_thread.daemon = True # Allows the program to exit even if this thread is running
discovery_thread.start()
time.sleep(10)
if sys.argv[5] == "Node1":
    print("ADDING DATA")
    node.add_data(data)
print(f"the node has {len(node.communication_manager.data_manager.local_partition)} rows")
time.sleep(100)
# node.communication_manager.chunk_and_send_data(data)