from torch import nn
import torch

class PyTorchSimpleNN(nn.Module):
    def __init__(self, input_dim=10, output_dim=1):
        super(PyTorchSimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 50)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(50, output_dim)
        # self.optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        # self.criterion = nn.CrossEntropyLoss()
        
    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))
