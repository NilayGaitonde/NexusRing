"""
This will house the main all-ring reduce functionality.
"""
from typing import Any, List, Dict
from data_sharing_pb2 import Data, TensorInfo, GradientMetadata
from routingtable import RoutingTable
import threading
import numpy as np
import threading
import datetime

class GradientManager:
    def __init__(self):
        self.gradients = list()
        self.gradient_sharing = threading.Event()
        self.partial_aggregated_chunks = dict()
        self.framework = ""
        self.logical_node_id = 0
        self.distributed_barrier = threading.Condition()
        self.node_step_map = dict()
        self.all_reduce_phase = 0
        self.step_complete = -1
        self.ready_for_barrier = False
        self.all_reduce_phase_mapping = {
            "IDLE" : 0,
            "REDUCE_SCATTER" : 1,
            "ALL_GATHER" : 2,
            "COMPLETED" : 3,
            "ERROR" : 4
        }
        self.routing_table = None
    
    def get_gradients(self,model:Any,framework:str) -> None:
        self.framework = framework
        all_grads = list()
        if framework == "pytorch":
            for param in model.parameters():
                if param.grad is None:
                    raise RuntimeError("Please transfer gradients only after one backward pass. Model gradients not available.")
                else:
                    all_grads.append(param.grad.view(-1).cpu().numpy())
            self.gradients = np.concatenate(all_grads)
    
    def update_node_step_map(self,routing_table:Dict[str,List]) -> None:
        for node,info in routing_table.items():
            self.node_step_map[node] = {"All Reduce Step":info["All Reduce Step"],"All Reduce Phase":info["All Reduce Phase"],"Ready for barrier":info["Ready for barrier"]}
            print(f"Updated {node}: {self.node_step_map[node]}")

    def initialize_chunk_reduce_scatter(self, no_of_nodes:int) -> None:
        current_index = 0
        chunk_size = len(self.gradients)//no_of_nodes
        remainder = len(self.gradients) % no_of_nodes
        print("No. of gradients:",len(self.gradients),"\nNo. of nodes:",no_of_nodes,"\nSize of each chunk:",chunk_size,"\nRemainder:",remainder)
        for i in range(0,no_of_nodes):
            chunk_len = chunk_size + (1 if i < remainder else 0)
            chunk_data = self.gradients[current_index : current_index + chunk_len]
            self.partial_aggregated_chunks[i] = chunk_data.copy()
            current_index += chunk_len
        print("There are",len(self.partial_aggregated_chunks.keys()),"chunks")

    def choose_gradient_to_send(self,step:int,no_of_nodes:int,logical_node_id:int) -> List[np.ndarray]:
        index = (logical_node_id - step + no_of_nodes) % no_of_nodes
        return self.partial_aggregated_chunks[index], index 
        
    def deserialize_numpy_array(self,tensor_info: TensorInfo) -> np.ndarray:
        """Converts a TensorInfo protobuf message back to a NumPy array."""
        return np.frombuffer(tensor_info.data, dtype=np.dtype(tensor_info.dtype)).reshape(tensor_info.shape)

    def process_gradient_from_node(self, sender_identity:str, data_proto:Data):
        if data_proto.nodeUuid != sender_identity:
            print(f"Sender ID {data_proto.nodeUuid} does not match expected source ID {sender_identity}. Ignoring data.")
            return
        chunk_index, nodes_count, chunksize, weight = data_proto.gradient_metadata.chunk_index, data_proto.gradient_metadata.nodes_count, data_proto.gradient_metadata.chunk_size, data_proto.gradient_metadata.weight
        if len(self.partial_aggregated_chunks.keys()) == 0:
            self.initialize_chunk_reduce_scatter(nodes_count)
            print(f"There are {len(self.partial_aggregated_chunks.keys())} chunks in the partial_aggregated_chunks")
        deserialised_gradients = self.deserialize_numpy_array(data_proto.tensors[0])
        print("Chunk index",chunk_index)
        self.partial_aggregated_chunks[chunk_index] += deserialised_gradients
        # print(self.node_step_map)
    
    def check_barrier_status(self,step):
        with self.routing_table.lock:
            node_ids_behind = list()
        # check if all nodes are on the same step. As i iterate try to find a node that is not the same
            for node_id, node_info in self.routing_table.table.items():
                if node_info["All Reduce Step"] < step and not node_info["Ready for barrier"] and not node_info["All Reduce Phase"]=="REDUCE_SCATTER":
                    node_ids_behind.append(node_id)
            if len(node_ids_behind) == 0:
                return True
            else:
                print(f"Waiting on {node_ids_behind}")
                return False


if __name__ == "__main__":
    import torch
    from simplemlp import PyTorchSimpleNN, NumSymDataset, HandwritingRecogniser, accuracy, train_epoch, training_loop
    node1 = PyTorchSimpleNN()
    print("CHECKNIG")
    node1.load_state_dict(torch.load("Node1.pth",weights_only=True))
    node1(torch.randn(50,10)).mean().backward()
    gr = GradientManager()
    gr.get_gradients(node1)
    chunked_gradients = gr._initialize_chunk_reduce_scatter(["Node1","Node2","Node3","Node4","Node5"])
    for node_id, chunk in chunked_gradients.items():
        print(node_id,type(chunk))

