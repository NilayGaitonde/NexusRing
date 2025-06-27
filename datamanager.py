from typing import List, Any, Union, Dict
import numpy as np
from uhashring import HashRing
import json
import hashlib
from data_sharing_pb2 import Data, MatrixRow

class DataManager:
    """
    Manages all the data and how it flows throughout the application
    """
    def __init__(self,nodes:List[str],hash_fn:str="ketama"):
        self.nodes = nodes
        self.hr = HashRing(nodes=nodes,hash_fn=hash_fn)
        self.local_partition = list()

    def __repr__(self):
        return f"DataManager(nodes={self.nodes})"
    
    def get_data_partitions(self,data:Union[np.ndarray, List[Dict], List[Any]]) -> List[List[Any]]:
        """
        Returns the data partitions for each node
        Args:
            data (list): Data to be partitioned
        Returns:
            list: List of data partitions for each node
        """
        distributed_data = {node_id: [] for node_id in self.nodes}
        rows_to_process = list()
        if isinstance(data, np.ndarray):
            if data.ndim == 0:
                rows_to_process = [data.item()]
            elif data.ndim == 1:
                rows_to_process = [data]
            else:
                rows_to_process = [data[i] for i in range(data.shape[0])]
        elif isinstance(data, list):
            rows_to_process = data
        else:
            raise TypeError("Unsupported data type for get_data_distribution. Expected np.ndarray or list.")
        
        for row in rows_to_process:
            bucket = self._consistent_hash_row_string(row)
            distributed_data[bucket].append(row)
        
        return distributed_data

    def process_data_from_node(self, source_node_id:str, data_chunk_proto:Data) -> None:
        """
        Adds data to the node's local manager so that it is accesible through the class
        Args:
            data (Union[np.ndarray, List[Dict], List[Any]]): Data to be added and redistributed.
        """

        if data_chunk_proto.nodeUuid != source_node_id:
            print(f"Sender ID {data_chunk_proto.nodeUuid} does not match expected source ID {source_node_id}. Ignoring data.")
            return
        
        matrix = np.zeros((0, len(data_chunk_proto.row[0].values)), dtype=float) if data_chunk_proto.row else np.zeros((0, 0), dtype=float)
        for row_proto in data_chunk_proto.row:
            if len(row_proto.values) > 0:
                matrix_row = np.array(row_proto.values)
                if matrix.size == 0:
                    matrix = matrix_row
                else:
                    matrix = np.vstack((matrix, matrix_row))
        
        self.local_partition = matrix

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
        
        print("Splitting data again")
    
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
    
    def _consistent_hash_row_string(self,row:Any) -> str:
        key = self._get_row_string(row)
        hash_key = hashlib.sha256(key.encode("utf-8")).hexdigest()
        bucket = self.hr.get_node(hash_key)
        return bucket

if __name__ == "__main__":
    dm = DataManager(nodes=["Node1", "Node2", "Node3"])
    data = np.random.randn(100,100,100)
    partitions = dm.get_data_partitions(data)
    for node, partition in partitions.items():
        print(f"Node: {node}, Partition len: {len(partition)}")