"""
1. Getting a numpy array dataset
2. Assigning unique value based on time
3. Hash everything
4. Pass key into a uhashring or something, all nodes get data.
5. In the event of a node failure
    a. 
"""


import numpy as np
from uhashring import HashRing
from mmh3 import hash as m3h
data = np.random.randn(1000,1000,10)
print(data.shape)

hr = HashRing(nodes=["Node1","Node2","Node3"])
target_node = hr.get_node("Nilay Gaitonde")
print(target_node)
hr.remove_node("Node3")
target_node = hr.get_node("Nilay Gaitonde")
print(target_node)
# hr.add_node("Node3",{
#     'hostname': 'Node3',
#          'instance': None,
#          'nodename': 'Node3',
#          'port': None,
#          'vnodes': 40,
#          'weight': 1
#         })
hr.add_node("Node3")
target_node = hr.get_node("Nilay Gaitonde")
print(target_node)