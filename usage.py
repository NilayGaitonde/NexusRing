# this is how i am hoping/wishing the system is used.

"""
    ```python usage.py 5555 6000 7000 127.0.0.1 True Node1```
"""

import numpy as np
from node import Node
import sys
import threading
import time
from simplemlp import PyTorchSimpleNN, NumSymDataset, HandwritingRecogniser
import torch
import warnings
from torchvision.transforms import ToTensor,v2
from torch.utils.data import DataLoader, Dataset
warnings.filterwarnings("ignore")

numsym_compose = v2.Compose([
    v2.RandomAdjustSharpness(2),
    v2.RandomHorizontalFlip(p=0.3),
    v2.RandomRotation(degrees=15),
    v2.ToDtype(torch.float32, scale=True),
    v2.Resize((28, 28)),
    v2.ToTensor(),
])

# node initialisation
node = Node(heartbeat_thread_port=int(sys.argv[1]),router_thread_port=int(sys.argv[2]),data_thread_port=int(sys.argv[3]),introductionNodeIPAddress=sys.argv[4],nodeID=sys.argv[6],isMainNode=sys.argv[5])
node.begin()

data = np.random.rand(1000,10)
time.sleep(10)
# model and data creating
model = PyTorchSimpleNN()
test = NumSymDataset("/Users/nilaygaitonde/Documents/Projects/Maths/datasets/symbols",transform=numsym_compose)
test_loader = DataLoader(test,batch_size=512,shuffle=True)
model = HandwritingRecogniser(len(test.classes))
print("Total number of rows",len(test))

model = node.add_model(model, framework="pytorch", model_weights=model.state_dict())
torch.save(model.state_dict(), f"{sys.argv[6]}.pth")
node._compare_state_dicts(sd1=torch.load("Node1.pth", weights_only=True), sd2=model.state_dict())
if sys.argv[6] == "Node1":
    print("ADDING DATA")
    node.add_data(iter(test_loader))
    # torch.save(model.state_dict(), "Node1.pth")

data = node.get_data()
# time.sleep(200)