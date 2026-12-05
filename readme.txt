the message will have to contain 
    - the actual data that will be serialised
    - the current node_id
    - the node that started the job
    - the message type (parameter, gradients etc)
    - shape of data
    - ring position
    - current_loss
    - gradients


class Trainer:
    """
    This is the master class which will have the main logic flow. It will perform the following tasks:
    1. System Requirements
        - Generate node ID
        - Gather system stats
    2. Discovery
        - Discover other nodes
        - Send node ID to master node
    3. Load
        - Model
        - Dataset
        - Worker
        - Optimizer
    4. Check if system is enough
        - If RAM has enough space to run/train entire model
        YES: 
            - Start training
        NO:
            - Check if there is another node available:
                - If yes, send the model to that node
                - If no, send a message to the master node
    5. Start training
    6. After each training epoch for the current node send gradients to the next node.
    """

import sys
import os

class System:
    """
    This class will hold all the device/system specifications like the CPU, RAM, GPU stats, the device ID, etc
    It will also hold the list of all the nodes and the neighbors of the current node. At each step, we can update the neighbor nodes
    """

class Worker:
    """
    The worker class is responsible for actually executing the model, calculating the gradients and updating the model parameters.
    """
    


TODO:
- Nodes not getting taking part update
- Use node1 to tell the other nodes which ones will be participating since node1 has all the batch details