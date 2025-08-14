from typing import List, Any, Union, Dict, Iterator
import numpy as np
from uhashring import HashRing
import json
import hashlib
from data_sharing_pb2 import Data, TensorInfo, DataManifest, BatchList
import pickle
from torch.utils.data import DataLoader
import datetime
import threading

class DataManager:
    """
    Manages all the data and how it flows throughout the application
    """
    def __init__(self,nodes:List[str],hash_fn:str="ketama"):
        self.nodes = nodes
        self.hr = HashRing(nodes=nodes,hash_fn=hash_fn)
        self.local_partition = list()
        self.wait_for_data = threading.Event()

    def __repr__(self):
        return f"DataManager(nodes={self.nodes})"
     
    def get_data_partitions(self, data_iterator: Iterator[Any]) -> Union[DataManifest, Dict[str, List[List[np.ndarray]]]]:
        """
        Takes a framework-agnostic data iterator and partitions its batches
        across nodes using consistent hashing.

        Note: This implementation is for demonstration. A truly decentralized
        system would avoid loading the entire dataset on one node.
        """
        batches_to_distribute = []
        distributed_batches = {node_id: [] for node_id in self.nodes}
        total_batches = 0
        nodes_taking_part = list()
        partitions_for_manifest: Dict[str, BatchList] = {node_id: BatchList() for node_id in self.nodes}

        for batch_components in data_iterator:
            current_batch_np = []
            if isinstance(batch_components, (tuple, list)):
                for item in batch_components:
                    if hasattr(item, 'cpu') and hasattr(item, 'numpy'):
                        current_batch_np.append(item.cpu().numpy())
                    elif hasattr(item, 'numpy'):
                        current_batch_np.append(item.numpy())
                    elif isinstance(item, np.ndarray):
                        current_batch_np.append(item)
                    else:
                        raise TypeError(f"Unsupported data type within batch: {type(item)}")
            elif hasattr(batch_components, 'cpu') and hasattr(batch_components, 'numpy'):
                current_batch_np.append(batch_components.cpu().numpy())
            elif hasattr(batch_components, 'numpy'):
                current_batch_np.append(batch_components.numpy())
            elif isinstance(batch_components, np.ndarray):
                current_batch_np.append(batch_components)
            else:
                raise TypeError(f"Unsupported batch type from iterator: {type(batch_components)}")
            
            batches_to_distribute.append(current_batch_np)

        for batch in batches_to_distribute:
            if not batch:
                continue
            key = self._get_batch_string(batch[0])
            bucket = self._consistent_hash_row_string(key)
            distributed_batches[bucket].append(batch)
            partitions_for_manifest[bucket].batch_ids.append(key)
            total_batches += 1
        
        manifest = DataManifest(
            manifest_id=hashlib.sha256(str(partitions_for_manifest).encode()).hexdigest(),
            timestamp=datetime.datetime.now().isoformat(),
            total_batches=total_batches
        )
        for node_id, batch_list in partitions_for_manifest.items():
            manifest.partitions[node_id].CopyFrom(batch_list)
            print(f"Node {node_id} has {len(batch_list.batch_ids)} batches.")
            if len(batch_list.batch_ids) > 0:
                nodes_taking_part.append(node_id)
        manifest.nodes_taking_part.extend(nodes_taking_part)
        return manifest, distributed_batches
    
    def deserialize_numpy_array(self,tensor_info: TensorInfo) -> np.ndarray:
        """Converts a TensorInfo protobuf message back to a NumPy array."""
        return np.frombuffer(tensor_info.data, dtype=np.dtype(tensor_info.dtype)).reshape(tensor_info.shape)

    def process_data_from_node(self, source_node_id:str, data_chunk_proto:Data) -> None:
        """
        Adds data to the node's local manager so that it is accesible through the class
        Args:
            data (Union[np.ndarray, List[Dict], List[Any]]): Data to be added and redistributed.
        """

        if data_chunk_proto.nodeUuid != source_node_id:
            print(f"Sender ID {data_chunk_proto.nodeUuid} does not match expected source ID {source_node_id}. Ignoring data.")
            return
        deserialized_batch_tensors = []
        for tensor_info in data_chunk_proto.tensors:
            deserialized_batch_tensors.append(self.deserialize_numpy_array(tensor_info))
        self.local_partition.append(deserialized_batch_tensors)
        # print(f"Received batch with {len(self.local_partition)} tensors. Example shape of first tensor: {self.local_partition[0].shape}")
    def print_data(self):
        """
        Prints the local data partition for debugging purposes.
        """
        if self.local_partition.size == 0:
            print("No local data partition available.")
        else:
            print("Local Data Partition:")
            print(self.local_partition)

    def _add_node(self,nodes:Union[str,List[str]]):
        """
            Wrapper function for uhashring.HashRing.add_node(node).
            The function also re-evaluates what data to put into node.
            Args:
                nodes (list) :New node(s) to add
        """
        if isinstance(nodes,str):
            nodes = [nodes]
        for node in nodes:
            if node not in self.nodes:
                self.nodes.append(node)
                self.hr.add_node(node)
                # self.local_data_partitions[node] = []
        
        # print("Splitting data again")
    
    def _get_row_string(self,row:Any) -> str:
        """
            Converts numpy row to a concatenated string that will be hashed

            Args:
                row (Any): Input row which may be a numpy array, list or dictionary

            Returns:
                str: A concatenated string of the row
        
        """
        if isinstance(row,np.ndarray):
            return json.dumps(row.tolist(), separators=(',', ':'), sort_keys=False)
        elif isinstance(row, dict):
            return json.dumps(row, sort_keys=True, separators=(',', ':'))
        elif isinstance(row, (list, tuple)):
            return ';'.join(map(str, row))
        else:
            return str(row)
    
    def _get_batch_string(self,batch:Union[np.ndarray, List[Any]]) -> str:
        """
            Converts a batch of data to a concatenated string that will be hashed

            Args:
                batch (Union[np.ndarray, List[Any]]): Input batch which may be a numpy array or list

            Returns:
                str: A concatenated string of the batch
        
        """
        if isinstance(batch,np.ndarray):
            return json.dumps(batch.tolist(), separators=(',', ':'), sort_keys=False)
        elif isinstance(batch, list):
            return ';'.join(map(str, batch))
        else:
            return str(batch)
    
    def _consistent_hash_row_string(self,key:str) -> str:
        hash_key = hashlib.sha256(key.encode("utf-8")).hexdigest()
        bucket = self.hr.get_node(hash_key)
        return bucket

if __name__ == "__main__":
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

    numsym_compose = v2.Compose([
        v2.RandomAdjustSharpness(2),
        v2.RandomHorizontalFlip(p=0.3),
        v2.RandomRotation(degrees=15),
        v2.ToDtype(torch.float32, scale=True),
        v2.Resize((28, 28)),
        v2.ToTensor(),
    ])

    dm = DataManager(nodes=["Node1", "Node2", "Node3"])
    test = NumSymDataset("/Users/nilaygaitonde/Documents/Projects/Maths/datasets/symbols",transform=numsym_compose)
    test_loader = DataLoader(test,batch_size=512,shuffle=True)
    print(type(test_loader))

    data = np.random.rand(100,10)
    key = dm._get_batch_string(data)
    bucket = dm._consistent_hash_row_string(key)
    # partitions = dm.get_data_partitions(test_loader)
    # for node, partition in partitions.items():
    #     print(f"Node: {node}, Partition len: {len(partition)}")