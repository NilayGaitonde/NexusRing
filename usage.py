# this is how i am hoping/wishing the system is used.

"""
    ```python usage.py 5555 6000 7000 127.0.0.1 True Node1```
"""

import numpy as np
from node import Node
import sys
import time
from simplemlp import PyTorchSimpleNN, NumSymDataset, HandwritingRecogniser, SimpleCNN
import torch
from torch import nn
import warnings
from torchvision.transforms import ToTensor,v2
from torch.utils.data import DataLoader, Dataset
warnings.filterwarnings("ignore")


def accuracy(true_y, pred_y):
    return (true_y == pred_y).float().mean()
def train_epoch(model, device, loss_fn,optimizer, X,y):
    logits = model(X)
    loss = loss_fn(logits, y)
    y_pred = torch.argmax(logits,dim=1)
    acc = accuracy(y,y_pred)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss,logits,acc
    
def training_loop(dataset,n_epochs, model, device, loss_fn, optimizer,batch_interval=10,epoch_interval=1):
    model = model.to(device)
    print("traaining started")
    for epoch in range(n_epochs):
        for i, (X,y) in enumerate(dataset):
            X = X.to(device)
            y = y.to(device)
            loss,logits,acc = train_epoch(model,device,loss_fn,optimizer,X,y)
            # break
            if i % batch_interval == 0:
                print(f"Epoch: {epoch}, Batch: {i}, Loss: {loss} , Accuracy: {acc}")
            node.share_gradients(model)
            return
        if epoch % epoch_interval == 0:
            print(f"Epoch: {epoch}, Loss: {loss}")

numsym_compose = v2.Compose([
    v2.RandomAdjustSharpness(2),
    v2.RandomHorizontalFlip(p=0.3),
    v2.RandomRotation(degrees=15),
    v2.ToDtype(torch.float32, scale=True),
    v2.Resize((28, 28)),
    v2.ToTensor(),
])


"""
Stuff that is actually a safety thing
"""
# always delete any files that are of the form NodeX.pth
import os
try:
    for file in os.listdir("."):
        if file.startswith("Node") and file.endswith(".pth"):
            os.remove(file)
            print(f"Removed {file} to prevent conflicts.")
except FileNotFoundError:
    print("")

# node initialisation
node = Node(heartbeat_thread_port=int(sys.argv[1]),router_thread_port=int(sys.argv[2]),data_thread_port=int(sys.argv[3]),introductionNodeIPAddress=sys.argv[4],nodeID=sys.argv[6],isMainNode=sys.argv[5])
node.begin()

data = np.random.rand(1000,10)
time.sleep(10)
# model and data creating
# test = NumSymDataset("/Users/nilaygaitonde/Documents/Projects/Maths/datasets/symbols",transform=numsym_compose)
# test_loader = DataLoader(test,batch_size=512,shuffle=True)
# model = HandwritingRecogniser(len(test.classes))
# print("Total number of rows",len(test))

num_dummy_samples = 10
dummy_X = torch.randn(num_dummy_samples, 1, 28, 28)
dummy_y = torch.randint(0, 10, (num_dummy_samples,))
dummy_dataset = torch.utils.data.TensorDataset(dummy_X, dummy_y)
test_loader = DataLoader(dummy_dataset, batch_size=2, shuffle=True)
print(f"Using a DUMMY dataset with {len(dummy_dataset)} samples for testing gradient sharing.")
model = SimpleCNN(num_dummy_samples)

model = node.add_model(model, framework="pytorch", model_weights=model.state_dict())
torch.save(model.state_dict(), f"{sys.argv[6]}.pth")
node._compare_state_dicts(sd1=torch.load("Node1.pth", weights_only=True), sd2=model.state_dict())
if sys.argv[6] == "Node1":
    print("ADDING DATA")
    node.add_data(iter(test_loader))
    # torch.save(model.state_dict(), "Node1.pth")

data = node.get_data()
lr = 0.01
n_epochs = 10
lr = 1e-4
loss_fn = nn.CrossEntropyLoss() 
optimizer = torch.optim.Adam(model.parameters(),lr=lr)
print(node.model_manager.device)
training_loop(test_loader,n_epochs,model,node.model_manager.device,loss_fn,optimizer)
time.sleep(200)