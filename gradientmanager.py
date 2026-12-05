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
        self.partial_aggregated_chunks = dict()
        self.framework = ""
        self.logical_node_id = 0
        self.distributed_barrier = threading.Condition()
        self.node_step_map = dict()
        self.all_reduce_phase = 0
        self.step_complete = -1
        self.ready_for_barrier = False
        self.gradients_ready = threading.Event()
        self.buffered_gradients = list()
        self.all_reduce_phase_mapping = {
            "IDLE" : 0,
            "REDUCE_SCATTER" : 1,
            "ALL_GATHER" : 2,
            "COMPLETED" : 3,
            "ERROR" : 4
        }
        self.routing_table = None
        self.nodes_taking_part = None
        # Ring all-reduce state, guarded by state_cv
        self.state_cv = threading.Condition()
        self.current_round = 0
        self.num_chunks = 0
        self.received_steps = set()  # {(phase, step)} received from the left neighbour this round
    
    def get_gradients(self,model:Any,framework:str) -> None:
        """Flattens the model's gradients into one 1D numpy array in self.gradients."""
        self.framework = framework
        if framework == "pytorch":
            all_grads = list()
            for param in model.parameters():
                if param.grad is None:
                    raise RuntimeError("Please transfer gradients only after one backward pass. Model gradients not available.")
                all_grads.append(param.grad.view(-1).cpu().numpy())
            self.gradients = np.concatenate(all_grads)
        else:
            raise NotImplementedError(f"Gradient sharing is only implemented for pytorch, not '{framework}'.")

    def set_gradients(self,model:Any,flat:np.ndarray) -> None:
        """Writes a flat gradient vector back into the model's .grad tensors (pytorch)."""
        import torch
        offset = 0
        for param in model.parameters():
            n = param.numel()
            piece = torch.from_numpy(flat[offset:offset + n].copy()).view_as(param.grad)
            param.grad.copy_(piece.to(param.grad.device, param.grad.dtype))
            offset += n
        if offset != len(flat):
            raise RuntimeError(f"Reduced gradient has {len(flat)} values but the model has {offset} parameters.")

    def begin_round(self,model:Any,framework:str,no_of_nodes:int) -> int:
        """
        Starts a new all-reduce round: snapshots local gradients, splits them into chunks
        and replays any chunks that peers sent for this round before we were ready.
        """
        self.get_gradients(model,framework)
        with self.state_cv:
            self.current_round += 1
            self.received_steps = set()
            self.num_chunks = no_of_nodes
            self.initialize_chunk_reduce_scatter(no_of_nodes)
            self.gradients_ready.set()
            buffered, self.buffered_gradients = self.buffered_gradients, list()
            for sender_identity, data_proto in buffered:
                self._handle_chunk_locked(sender_identity, data_proto)
            self.state_cv.notify_all()
            return self.current_round

    def wait_for_step(self,phase:int,step:int,timeout:float=60.0) -> bool:
        """Blocks until the chunk for (phase, step) has arrived from the left neighbour."""
        with self.state_cv:
            return self.state_cv.wait_for(lambda: (phase,step) in self.received_steps, timeout=timeout)

    def finish_round(self,model:Any) -> None:
        """Reassembles the reduced chunks, averages them and writes them into the model's gradients."""
        with self.state_cv:
            n = self.num_chunks
            flat = np.concatenate([self.partial_aggregated_chunks[i] for i in range(n)]) / n
            self.gradients_ready.clear()
        self.set_gradients(model,flat)

    def update_node_step_map(self,routing_table:Dict[str,List]) -> None:
        for node,info in routing_table.items():
            self.node_step_map[node] = {"All Reduce Step":info["All Reduce Step"],"All Reduce Phase":info["All Reduce Phase"],"Ready for barrier":info["Ready for barrier"]}
            print(f"Updated {node}: {self.node_step_map[node]}")

    def initialize_chunk_reduce_scatter(self, no_of_nodes:int) -> None:
        self.partial_aggregated_chunks = dict()
        current_index = 0
        chunk_size = len(self.gradients)//no_of_nodes
        remainder = len(self.gradients) % no_of_nodes
        for i in range(0,no_of_nodes):
            chunk_len = chunk_size + (1 if i < remainder else 0)
            chunk_data = self.gradients[current_index : current_index + chunk_len]
            self.partial_aggregated_chunks[i] = chunk_data.copy()
            current_index += chunk_len

    def choose_gradient_to_send(self,step:int,no_of_nodes:int,logical_node_id:int,phase:int=1) -> List[np.ndarray]:
        """
        Reduce-scatter (phase 1): node i sends chunk (i - step) and ends up owning reduced chunk (i + 1).
        All-gather (phase 2): node i starts by sending its reduced chunk (i + 1) and then forwards what it received.
        """
        if phase == self.all_reduce_phase_mapping["ALL_GATHER"]:
            index = (logical_node_id + 1 - step) % no_of_nodes
        else:
            index = (logical_node_id - step) % no_of_nodes
        with self.state_cv:
            return self.partial_aggregated_chunks[index].copy(), index

    def deserialize_numpy_array(self,tensor_info: TensorInfo) -> np.ndarray:
        """Converts a TensorInfo protobuf message back to a NumPy array."""
        return np.frombuffer(tensor_info.data, dtype=np.dtype(tensor_info.dtype)).reshape(tensor_info.shape)

    def process_gradient_from_node(self, sender_identity:str, data_proto:Data):
        if data_proto.nodeUuid != sender_identity:
            print(f"Sender ID {data_proto.nodeUuid} does not match expected source ID {sender_identity}. Ignoring data.")
            return
        with self.state_cv:
            self._handle_chunk_locked(sender_identity, data_proto)
            self.state_cv.notify_all()

    def _handle_chunk_locked(self, sender_identity:str, data_proto:Data) -> None:
        """Applies one chunk. Caller must hold state_cv."""
        meta = data_proto.gradient_metadata
        if meta.round > self.current_round:
            # sender is ahead of us (or we haven't computed local gradients yet)
            self.buffered_gradients.append((sender_identity, data_proto))
            return
        if meta.round < self.current_round:
            print(f"Dropping stale gradient chunk from {sender_identity} (round {meta.round}, current {self.current_round})")
            return
        incoming = self.deserialize_numpy_array(data_proto.tensors[0])
        if meta.phase == self.all_reduce_phase_mapping["ALL_GATHER"]:
            self.partial_aggregated_chunks[meta.chunk_index] = incoming.copy()
        else:
            self.partial_aggregated_chunks[meta.chunk_index] += incoming
        self.received_steps.add((meta.phase, meta.step))

    def check_barrier_status(self,step):
        with self.routing_table.lock:
            node_ids_behind = list()
            for node_id, node_info in self.routing_table.table.items():
                if node_id in self.nodes_taking_part:
                    node_step = node_info["All Reduce Step"]
                    ready = node_info["Ready for barrier"]
                    phase = node_info["All Reduce Phase"]
                    print(f"[{datetime.datetime.now()}][barrier] {node_id}: step={node_step}, ready={ready}, phase={phase}")
                    if node_step < step:
                        node_ids_behind.append(node_id)
            if len(node_ids_behind) == 0:
                print(f"[barrier] All nodes reached step {step}")
                return True
            else:
                print(f"Waiting on {node_ids_behind} for step {step}")
                return False

