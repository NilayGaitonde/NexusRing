from typing import List, Any, Union
import numpy as np
from uhashring import HashRing
import json
import hashlib

class DataManager:
    """
    Manages all the data and how it flows throughout the application
    """
    def __init__(self,nodes:List[str],hash_fn:str="ketama",data:Any=None):
        self.nodes = nodes
        self.hr = HashRing(nodes=nodes,hash_fn=hash_fn)
        self.local_data_partitions = {node: [] for node in nodes}
        self.data = []

    def add_data(self,data:np.ndarray=None):
        """
            This function loads the data and divides it across all the nodes using uhashring

            Args:
                data: A numpy array of the data that is going to be used for training
        """
        # print(data is not None,self.data is not None,data is not None or self.data is not None)
        print("data is None",data is None)
        # assert data is not None or self.data is not None, "data attribute can't be empty"
        # assert type(data) in [np.ndarray, dict, list], "data needs to be a numpy array, dictionary or list"
        for node in self.nodes:
            self.local_data_partitions[node] = []
        
        if data is None:
            data = self.data

        if isinstance(data,np.ndarray):
            if data.ndim==1:
                rows_to_process = [data]
            else:
                rows_to_process = data
            
            for i,row in enumerate(rows_to_process):
                target_node = self._consistent_hash_row_string(row)
                self.local_data_partitions[target_node].append(row)

        if data is not None:
            self.data = data 
        
        for node in self.nodes:
            print(f"{node}: {len(self.local_data_partitions[node])}")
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
                self.local_data_partitions[node] = []
        
        print("Splitting data again")
        self.add_data()
    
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