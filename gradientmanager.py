"""
This will house the main all-ring reduce functionality.
"""
from typing import Any, List
from data_sharing_pb2 import Data, TensorInfo, GradientMetadata
import threading
import numpy as np

class GradientManager:
    def __init__(self):
        self.gradients = list()
        self.gradient_chunks = dict()
        self.gradient_sharing = threading.Event()
    
    def get_gradients(self,model:Any,framework:str):
        if framework == "pytorch":
            for param in model.parameters():
                if param.grad is None:
                    raise RuntimeError("Please transfer gradients only after one backward pass. Model gradients not available.")
                else:
                    self.gradients.extend(param.grad.view(-1).cpu().numpy())

    def split_gradients(self, nodes:List[str],framework:str):
        current_index = 0
        no_of_nodes = len(nodes)
        chunk_size = len(self.gradients)//no_of_nodes
        remainder = len(self.gradients) % no_of_nodes
        print("No. of gradients:",len(self.gradients),"\nNo. of nodes:",no_of_nodes,"\nSize of each chunk:",chunk_size,"\nRemainder:",remainder)
        for i in range(0,no_of_nodes):
            if i < remainder:
                node_chunk_size = chunk_size + 1
            else:
                node_chunk_size = chunk_size
            self.gradient_chunks[nodes[i]] = np.array(self.gradients[current_index:current_index+node_chunk_size-1])
            current_index+= chunk_size
        return self.gradient_chunks

    def deserialize_numpy_array(self,tensor_info: TensorInfo) -> np.ndarray:
        """Converts a TensorInfo protobuf message back to a NumPy array."""
        return np.frombuffer(tensor_info.data, dtype=np.dtype(tensor_info.dtype)).reshape(tensor_info.shape)

    def process_gradient_from_node(self, sender_identity:str, data_proto:Data):
        if data_proto.nodeUuid != sender_identity:
            print(f"Sender ID {data_proto.nodeUuid} does not match expected source ID {sender_identity}. Ignoring data.")
            return
        deserialised_gradients = self.deserialize_numpy_array(data_proto.tensors[0])
        startindex, endindex, chunksize, weight = data_proto.gradient_metadata.start_index, data_proto.gradient_metadata.end_index, data_proto.gradient_metadata.chunk_size, data_proto.gradient_metadata.weight
        self.gradients[startindex:endindex] = np.mean([self.gradients[startindex:endindex-1],deserialised_gradients],axis=0)

    
if __name__ == "__main__":
    import torch
    from simplemlp import PyTorchSimpleNN, NumSymDataset, HandwritingRecogniser, accuracy, train_epoch, training_loop
    node1 = PyTorchSimpleNN()
    node1.load_state_dict(torch.load("Node1.pth",weights_only=True))
    node1(torch.randn(50,10)).mean().backward()
    gr = GradientManager()
    gr.get_gradients(node1)
    chunked_gradients = gr.split_gradients(["Node1","Node2","Node3","Node4","Node5"])
    for node_id, chunk in chunked_gradients.items():
        print(node_id,type(chunk))

