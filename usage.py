# this is how i am hoping/wishing the system is used.

"""
    Arguments: heartbeat_port router_port data_port introduction_ip is_main node_id [min_nodes]
    Two machines: python usage.py 5555 6000 7000 <main laptop LAN IP> True Node1 2
                  python usage.py 5555 6000 7000 <main laptop LAN IP> False Node2
    ```python usage.py 5555 6000 7000 127.0.0.1 True Node1```
    ```python usage.py 5556 6001 7001 127.0.0.1 False Node2```
    ```python usage.py 5557 6002 7002 127.0.0.1 False Node3```
    ```python usage.py 5558 6003 7003 127.0.0.1 False Node4```
    ```python usage.py 5559 6004 7004 127.0.0.1 False Node5```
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
def train_epoch(model, device, loss_fn,optimizer, X=None,y=None):
    """
    One training step. With X=None this node has no batch left this epoch: it still joins the
    all-reduce with weight 0 and applies the shared gradients so its weights stay in sync.
    """
    optimizer.zero_grad()
    if X is None:
        loss = logits = acc = None
        weight = 0.0
    else:
        logits = model(X)
        loss = loss_fn(logits, y)
        acc = accuracy(y,torch.argmax(logits,dim=1))
        loss.backward()
        weight = float(len(X))  # larger batches count for more in the average
    node.share_gradients(model, weight=weight)  # replaces each .grad with the weighted average across nodes
    optimizer.step()
    return loss,logits,acc
    
def evaluate(model, device, X, y):
    model.eval()
    with torch.no_grad():
        acc = accuracy(y.to(device), torch.argmax(model(X.to(device)), dim=1)).item()
    model.train()
    return acc

def training_loop(dataset,n_epochs, model, device, loss_fn, optimizer,batch_interval=10,epoch_interval=1):
    model = model.to(device)
    print("traaining started")
    rounds_per_epoch = node.rounds_per_epoch()  # the largest partition; nodes with fewer batches join with weight 0
    if dataset:
        print(f"Held-out accuracy before training: {evaluate(model, device, holdout_X, holdout_y):.3f}")
        print(f"{len(dataset)} local batches, {rounds_per_epoch} rounds per epoch")
        for epoch in range(n_epochs):
            loss_sum, acc_sum, steps = 0.0, 0.0, 0
            batches = iter(dataset)
            for i in range(rounds_per_epoch):
                batch = next(batches, None)
                if batch is None:
                    train_epoch(model,device,loss_fn,optimizer)
                    continue
                X,y = batch
                loss,logits,acc = train_epoch(model,device,loss_fn,optimizer,X.to(device),y.to(device))
                loss_sum += loss.item(); acc_sum += acc.item(); steps += 1
            if epoch % epoch_interval == 0:
                print(f"Epoch: {epoch}, Batches used: {steps}/{rounds_per_epoch}, Mean loss: {loss_sum/max(steps,1):.4f}, Mean train accuracy: {acc_sum/max(steps,1):.3f}, Held-out accuracy: {evaluate(model, device, holdout_X, holdout_y):.3f}")
        print("FINAL WEIGHT CHECKSUM", sum(p.detach().cpu().double().sum().item() for p in model.parameters()))
    else:
        print("This node is not taking part in the training")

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
node = Node(heartbeat_thread_port=int(sys.argv[1]),router_thread_port=int(sys.argv[2]),data_thread_port=int(sys.argv[3]),introductionNodeIPAddress=sys.argv[4],nodeID=sys.argv[6],isMainNode=sys.argv[5],own_ip=os.environ.get("NEXUSRING_IP"))
node.begin()

data = np.random.rand(1000,10)
time.sleep(10)
# model and data creating
# test = NumSymDataset("/Users/nilaygaitonde/Documents/Projects/Maths/datasets/symbols",transform=numsym_compose)
# test_loader = DataLoader(test,batch_size=512,shuffle=True)
# model = HandwritingRecogniser(len(test.classes))
# print("Total number of rows",len(test))

# Learnable synthetic task: each class is a fixed random 28x28 prototype plus noise.
# The generator is seeded so every node builds the same prototypes (needed for the held-out check).
NUM_CLASSES = 10
def make_synthetic(n_samples, seed):
    proto_gen = torch.Generator().manual_seed(0)
    prototypes = torch.randn(NUM_CLASSES, 1, 28, 28, generator=proto_gen)
    gen = torch.Generator().manual_seed(seed)
    y = torch.randint(0, NUM_CLASSES, (n_samples,), generator=gen)
    X = prototypes[y] + 1.5 * torch.randn(n_samples, 1, 28, 28, generator=gen)
    return torch.utils.data.TensorDataset(X, y)

dummy_dataset = make_synthetic(1600, seed=1)
holdout_X, holdout_y = make_synthetic(400, seed=2).tensors
test_loader = DataLoader(dummy_dataset, batch_size=16, shuffle=True)
print(f"Using a synthetic dataset with {len(dummy_dataset)} samples ({len(test_loader)} batches) for testing gradient sharing.")
model = SimpleCNN(NUM_CLASSES)

model = node.add_model(model, framework="pytorch", model_weights=model.state_dict())
print("model added")
torch.save(model.state_dict(), f"{sys.argv[6]}.pth")
if os.path.exists("Node1.pth"):  # only a same-folder debugging aid, other machines don't have this file
    node._compare_state_dicts(sd1=torch.load("Node1.pth", weights_only=True), sd2=model.state_dict())
if node.is_main_node:
    min_nodes = int(sys.argv[7]) if len(sys.argv) > 7 else 1  # wait for the other nodes before splitting the data
    print(f"Waiting for {min_nodes} nodes")
    node.wait_for_nodes(min_nodes)
    print("ADDING DATA")
    node.add_data(iter(test_loader))
    # torch.save(model.state_dict(), "Node1.pth")

data = node.get_data()
n_epochs = 15
lr = 1e-3
loss_fn = nn.CrossEntropyLoss() 
optimizer = torch.optim.Adam(model.parameters(),lr=lr)
time.sleep(10)
training_loop(data,n_epochs,model,node.model_manager.device,loss_fn,optimizer)
time.sleep(200)