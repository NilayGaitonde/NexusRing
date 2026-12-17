"""
    Run multiple workers in parallel to check the status of nodes.
    For each worker:
        - Generate a unique ID
        - Create a list for storing node IDs
        - Iterate through list of IDs and check if they are alive
        - If alive, add to the list of node IDs
        - If not alive, remove from the list of node IDs
    Node discovery:
        - A mixture of heartbeat signals and gossip protocols will be used
        - A heartbeat thread will essentially send heartbeat signals on a common port, let's say port 5555
        - All nodes listening to this port will receive the heartbeat signal with a uuid and a counter increased by 2
        - The listening nodes will check if the uuid is already in their list of node IDs or not and add 
        - On closing a heartbeat signal counter is increased by 1 instead of 2 to show that the heartbeat has been broken and the list must be updated
    Gradient sharing:
        - Once the nodes have discovered each other they'll have to start sending data and performing computations. 
        - Here the data will be split based on a hashing function first and then once each node gets its data the node will pass through the model 
            once passed through the model we will calculate the gradients. Once gradients are calculated all gradients will be shared throughout the network
            using gossips. Each gradient will also have some meta-data attached to it one part of the meta-data will be the weight attached to that node's gradient.
        - The gradient is multiplied with the weight and averaged to give us an aggregrate gradient. After a few iterations all nodes must have the same gradient and we start the next epoch.

        - A node will only invoke functions for the loss and model calculation, it will not make up the loss function on itself. The node's job is to ensure data has been loaded onto the correct device,
            and the gradient calculations have been propogated through the network properly. 
"""
"""
Each node will have a routing table. In the routing table each node will sort the table based on the timestamp the message was sent. This timestamp will be able to tell us how far each node
is from our node (directly proportional where the older the timestamp the further the node). This subset of nodes will be it's neighbors. It will keep in touch with these neighbors. 
"""

import threading
from datamanager import DataManager
from communicationmanager import CommunicationManager
from modelmanager import ModelManager
from typing import Any, Union, List, Dict, Literal
import numpy as np
from gradientmanager import GradientManager
from data_sharing_pb2 import Data, TensorInfo, GradientMetadata
import time
import datetime
import uuid
import zlib

class _RingChanged(Exception):
    """A node dropped out while an all-reduce attempt was running."""

_FRAMEWORKS = Literal["pytorch","tensorflow","mlx","jax"]
class Node:
    def __init__(self,heartbeat_thread_port:int=5555,router_thread_port:int=6000,data_thread_port:int=7000,introductionNodeIPAddress:str="127.0.0.1",nodeID:str="Node1",hash_fn:str="ketama",isMainNode:bool=False,introduction_port:int=5555,own_ip:str=None):
        """
        Represents a single node in the NexusRing distributed system.   
        Each node manages its own routing table, sends and receives heartbeat signals,
        and participates in a gossip protocol for disseminating node information.
        Args:
            heartbeat_thread_port (int): The port for sending and receiving heartbeat messages.
            router_thread_port (int): The port for the ROUTER socket used in gossip.
            introductionNodeIPAddress (str): The IP address of a known node to connect to initially.
            introduction_port (int): The heartbeat port of that node. Other peers are found through gossip.
            own_ip (str): The address this node binds to and advertises. Detected automatically when None.
            isMainNode (bool | str): True (or "True") for the node that holds the model and data.
            nodeID (str): A custom ID for the node. If None, a UUID will be generated.
            hash_fn (str): The hash function you want to use for data hashing. Default = ketama
        """
        self.id = str(uuid.uuid4()) if nodeID is None else nodeID
        self.is_main_node = isMainNode is True or isMainNode == "True"
        self.stop_event = threading.Event()
        self.local_data = list()
        self.communication_manager = CommunicationManager(
            stop_event=self.stop_event,
            heartbeat_thread_port=heartbeat_thread_port,
            router_thread_port=router_thread_port,
            data_port=data_thread_port,
            introductionNodeIPAddress=introductionNodeIPAddress,
            nodeID=self.id,
            is_main_node=self.is_main_node,
            introduction_port=introduction_port,
            own_ip=own_ip,
        )
        self.model_manager = None
        self.framework = "pytorch"

    def add_data(self,data:Union[np.ndarray, List[Dict], List[Any]]):
        """
        Adds data to the node's data manager and redistributes it across nodes.
        Args:
            data (Union[np.ndarray, List[Dict], List[Any]]): Data to be added and redistributed.
        """
        self.local_data = self.communication_manager.chunk_and_send_data(data)
    def wait_for_nodes(self, count:int, timeout:float=120.0) -> None:
        """Blocks until `count` nodes (including this one) are alive in the routing table."""
        table = self.communication_manager.routing_table
        deadline = time.time() + timeout
        while True:
            with table.lock:
                known = list(table.table)
            alive = [n for n in known if table.is_alive(n)]
            if len(alive) >= count:
                return
            if time.time() > deadline:
                raise TimeoutError(f"Only {len(alive)} of {count} nodes found after {timeout}s: {alive}")
            time.sleep(0.5)

    def begin(self):
        """
        Starts the node's discovery process, which includes setting up communication threads.
        This method should be called to initiate the node's functionality.
        """
        self.discovery_thread = threading.Thread(target=self.discovery, daemon=True)
        self.discovery_thread.start()

    def shutdown(self, grace:float=3.0, timeout:float=15.0) -> None:
        """
        Stops the node cleanly: waits `grace` seconds so peers can finish the last all-reduce round
        (leaving earlier would make them redo it without us), announces the departure through gossip,
        then stops and joins every background thread.
        """
        time.sleep(grace)
        self.stop_event.set()
        thread = getattr(self, "discovery_thread", None)
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                print(f"{self.id}: some threads did not stop within {timeout}s")
                return
        self.communication_manager.context.term()
        print(f"{self.id}: shut down")

    def _compare_state_dicts(self, sd1, sd2, rtol=1e-05, atol=1e-08):
        import torch
        if len(sd1) != len(sd2):
            print(f"State dicts have different number of keys: {len(sd1)} vs {len(sd2)}")
            return False

        for key in sd1:
            if key not in sd2:
                print(f"Key '{key}' found in first state_dict but not in second.")
                return False
            
            tensor1 = sd1[key]
            tensor2 = sd2[key]

            # Check if they are tensors (to avoid issues with non-tensor metadata if any)
            if not (isinstance(tensor1, torch.Tensor) and isinstance(tensor2, torch.Tensor)):
                print(f"Key '{key}' values are not both tensors. Skipping direct comparison.")
                if tensor1 != tensor2: # Fallback for non-tensor (e.g., bool/int metadata)
                    print(f"Non-tensor value mismatch for key '{key}': {tensor1} vs {tensor2}")
                    return False
                continue

            if not torch.allclose(tensor1, tensor2, rtol=rtol, atol=atol):
                print(f"Mismatch for key '{key}'!")
                print(f"  Node1 value: {tensor1}")
                print(f"  Node2 value: {tensor2}")
                print(f"  Difference (abs): {(tensor1 - tensor2).abs().max().item()}")
                return False
        
        print("All parameters are synchronized (within tolerance).")
        return True

    def add_model(self,model:Any,framework: _FRAMEWORKS,model_weights:Any,optimizer:Any=None,criterion:Any=None,force_device:str=None) -> Any:
        """
        Adds a model to the node's model manager. It is also a wrapper function for the ModelManager.load_model() function
        Args:
            model (Any): The model to be added, which should be compatible with the ModelManager.
            framework (_FRAMEWORKS): The framework used for the model. You could choose from ["pytorch", "tensorflow"].
            model_weights (Any): The initial weights of the model.
            optimizer (Any, optional): The optimizer to be used with the model. Defaults to None.
            criterion (Any, optional): The loss function to be used with the model. Defaults to None.
        """
        self.framework = framework
        self.model_manager = ModelManager(
            framework=framework,
            model=model,
            model_weights=model_weights,
            optimizer=optimizer,
            criterion=criterion
        )
        self.model_manager.init_weights.clear()
        self.communication_manager.model_manager = self.model_manager
        self.model_manager.load_model(model_path=model,model_weights=model_weights)
        if not self.is_main_node:
            print("waiting")
            self.communication_manager.request_model_weights()
            self.model_manager.init_weights.wait()
        print("Completed. Gotten initial weights")
        return self.model_manager.model
    
    def _check_peers(self, participants) -> bool:
        """Marks participants that left or went silent as dead. Returns True if the dead set grew."""
        cm = self.communication_manager
        gm = cm.gradient_manager
        newly_dead = [n for n in participants if n != self.id and n not in gm.dead_nodes and not cm.routing_table.is_alive(n)]
        for node_id in newly_dead:
            print(f"{self.id}: node {node_id} is gone, dropping it from the ring")
            gm.dead_nodes.add(node_id)
            cm.drop_peer(node_id)
        return bool(newly_dead)

    def share_gradients(self,model,timeout:float=60.0,weight:float=1.0):
        """
        Ring all-reduce (reduce-scatter then all-gather) over the nodes taking part in training.
        On return, every parameter's .grad holds the weighted average of the gradients across those
        nodes, so the caller should call optimizer.step() afterwards.

        weight is this node's share of the average, normally the number of samples behind its
        gradients. A node that has run out of batches while others still have data must keep calling
        this with weight=0 (its .grad may be None), so the ring keeps moving, and then call
        optimizer.step() like everyone else so its weights stay in sync.

        If a node leaves or stops sending heartbeats mid-round, it is dropped and the round is
        restarted on a smaller ring. With fewer than 2 nodes left the local gradients are kept.
        Raises TimeoutError if a live peer sends nothing for `timeout` seconds.
        """
        cm = self.communication_manager
        gm = cm.gradient_manager
        gm.routing_table = cm.routing_table
        manifest_nodes = sorted(cm.current_manifest.nodes_taking_part)
        if self.id not in manifest_nodes:
            return  # this node has no data

        if not gm.startup_gate_passed:
            # first round: wait until every participant has been discovered and marked as taking part
            deadline = time.time() + timeout
            while True:
                with cm.routing_table.lock:
                    ready = sorted(n for n, info in cm.routing_table.table.items() if info["Taking part"])
                if ready == manifest_nodes:
                    break
                if time.time() > deadline:
                    raise TimeoutError(f"Nodes {sorted(set(manifest_nodes) - set(ready))} never reported taking part")
                time.sleep(0.5)
            gm.startup_gate_passed = True

        round_no = gm.start_round()
        while True:
            self._check_peers(manifest_nodes)
            participants = [n for n in manifest_nodes if n not in gm.dead_nodes]
            gm.nodes_taking_part = participants
            if len(participants) < 2:
                print(f"{self.id}: no peers left, keeping local gradients")
                return
            try:
                self._run_ring(model, participants, round_no, timeout, weight)
                return
            except _RingChanged:
                print(f"{self.id}: restarting round {round_no} with a smaller ring")

    def _wait_for_step(self, participants, phase:int, step:int, timeout:float) -> None:
        """Waits for a chunk from the left neighbour while watching for dead peers."""
        gm = self.communication_manager.gradient_manager
        deadline = time.time() + timeout
        while not gm.wait_for_step(phase, step, timeout=1.0):
            if self._check_peers(participants):
                raise _RingChanged()
            if time.time() > deadline:
                raise TimeoutError(f"{self.id}: timed out waiting for phase {phase} step {step} (round {gm.current_round})")

    def _run_ring(self, model, participants, round_no:int, timeout:float, weight:float) -> None:
        cm = self.communication_manager
        gm = cm.gradient_manager
        n = len(participants)
        my_index = participants.index(self.id)
        right_node_id = participants[(my_index + 1) % n]
        rs, ag = gm.all_reduce_phase_mapping["REDUCE_SCATTER"], gm.all_reduce_phase_mapping["ALL_GATHER"]
        ring_id = zlib.crc32(",".join(participants).encode()) & 0x7FFFFFFF
        gm.begin_attempt(model, self.framework, n, ring_id, weight)

        def publish(phase, step, ready_flag):
            gm.all_reduce_phase, gm.step_complete, gm.ready_for_barrier = phase, step, ready_flag
            with cm.routing_table.lock:
                entry = cm.routing_table.table[self.id]
                entry["All Reduce Phase"], entry["All Reduce Step"], entry["Ready for barrier"] = phase, step, ready_flag

        publish(rs, -1, False)
        for phase in (rs, ag):
            for step in range(n - 1):
                if not (phase == rs and step == 0):
                    # the chunk sent now was received in the previous step
                    prev = (rs, n - 2) if (phase == ag and step == 0) else (phase, step - 1)
                    self._wait_for_step(participants, prev[0], prev[1], timeout)
                chunk, chunk_index = gm.choose_gradient_to_send(step, n, my_index, phase)
                data_proto = Data(
                    nodeUuid = self.id,
                    timestamp = datetime.datetime.now().isoformat(),
                    data_type = Data.GRADIENT,
                    tensors = [cm._serialise_numpy_array(chunk)],
                    gradient_metadata = GradientMetadata(
                        chunk_index = chunk_index,
                        chunk_size = len(chunk),
                        weight = 1,
                        nodes_count = n,
                        phase = phase,
                        step = step,
                        round = round_no,
                        ring_id = ring_id,
                    ),
                )
                cm.send_over_dealer(right_node_id, cm.routing_table.table.get(right_node_id), data_proto)
                publish(phase, step, True)

        # last chunk of the all-gather comes from the left neighbour
        self._wait_for_step(participants, ag, n - 2, timeout)
        gm.finish_round(model)
        publish(gm.all_reduce_phase_mapping["COMPLETED"], n - 2, False)
        print(f"{self.id}: all reduce round {round_no} completed with {n} nodes")

    def rounds_per_epoch(self) -> int:
        """
        Number of all-reduce rounds in one epoch: the size of the largest partition in the manifest.
        Nodes with fewer batches keep joining the ring with weight 0 for the remaining rounds.
        """
        manifest = self.communication_manager.current_manifest
        sizes = [len(manifest.partitions[n].batch_ids) for n in manifest.nodes_taking_part]
        return max(sizes) if sizes else 0

    def get_data(self):
        self.communication_manager.data_manager.wait_for_data.wait()
        print("Received all the data properly")
        framework = self.communication_manager.model_manager.framework if self.communication_manager.model_manager.framework is not None else None
        print(f"Total batches received: {len(self.communication_manager.data_manager.local_partition)}")
        # print(len(self.communication_manager.data_manager.local_partition[0]), "batches received")
        if framework is not None:
            if str(framework).lower() == "pytorch":
                import torch
                class BatchedNumpyDataset(torch.utils.data.Dataset):
                    def __init__(self, batches: list[np.ndarray]):
                        self.batches = batches

                    def __len__(self):
                        return len(self.batches)

                    def __getitem__(self, idx):
                        batch_of_arrays = self.batches[idx]
                        # Only squeeze dim 0 if it's a redundant batch wrapper (size 1),
                        # never squeeze channel dims or other meaningful dimensions
                        tensors = []
                        for arr in batch_of_arrays:
                            t = torch.from_numpy(np.array(arr))  # copy: frombuffer arrays are read-only
                            # keep integer arrays (e.g. class labels) as int64, floats as float32
                            t = t.long() if not t.is_floating_point() else t.float()
                            if t.dim() > 1 and t.shape[0] == 1:
                                t = t.squeeze(0)
                            tensors.append(t)
                        return tuple(tensors)
                try:
                    dataset = BatchedNumpyDataset(self.communication_manager.data_manager.local_partition)
                    return torch.utils.data.DataLoader(dataset,batch_size=None,shuffle=True)
                except ValueError as e:
                    return None
            else:
                import tensorflow as tf
                for i, data in enumerate(self.communication_manager.data_manager.local_partition):
                    self.communication_manager.data_manager.local_partition[i] = tf.convert_to_tensor(data)
        else:
            return self.communication_manager.data_manager.local_partition

    def discovery(self):
        """
        Starts all the necessary threads for node discovery and information sharing:
        - Heartbeat broadcast thread (PUB)
        - Heartbeat scanning thread (SUB)
        - Router thread (ROUTER)
        - Gossip thread (DEALER)
        - 
        It keeps the main thread alive until a shutdown signal (e.g., KeyboardInterrupt) is received,
        then gracefully stops all child threads.
        """
        heartbeat_thread = threading.Thread(target=self.communication_manager._heartbeat_thread_broadcast)
        scan_heartbeat_thread = threading.Thread(target=self.communication_manager._scan_heartbeat_broadcast)
        router_thread = threading.Thread(target=self.communication_manager._router_thread)
        gossip_thread = threading.Thread(target=self.communication_manager._gossip_thread)
        data_receiver_thread = threading.Thread(target=self.communication_manager._data_receiver_loop)
        data_receiver_thread.start()
        heartbeat_thread.start()
        scan_heartbeat_thread.start()
        router_thread.start()
        gossip_thread.start()
        try:
            while not self.stop_event.is_set():
                time.sleep(1)
        finally:
            heartbeat_thread.join()
            scan_heartbeat_thread.join()
            router_thread.join()
            gossip_thread.join()
            data_receiver_thread.join()