import threading
from datamanager import DataManager
from modelmanager import ModelManager
from gradientmanager import GradientManager
import socket as _socket
from routingtable import RoutingTable
import time
from typing import Any, Union, List
import zmq
from nodes_pb2 import NodeID, NodeIDs
import numpy as np
from data_sharing_pb2 import Data, TensorInfo, DataManifest
import io
import pickle
import datetime
import torch
import uuid

class CommunicationManager:
    # A weight request is answered at most this often per node, and a node repeats its request this often.
    # A 43 MB model takes several seconds over Wi-Fi, so answering every 1 s floods the link.
    WEIGHT_RESEND_S = 15.0
    def __init__(self,stop_event:threading.Event,heartbeat_thread_port:int=5555,router_thread_port:int=6000,data_port:int=7000,introductionNodeIPAddress:str="127.0.0.1",nodeID:str="Node1",is_main_node:bool=False,introduction_port:int=5555,own_ip:str=None):
        self.id = str(uuid.uuid4()) if nodeID is None else nodeID
        self.stop_event = stop_event
        self.heartbeat_thread_port = heartbeat_thread_port
        self.router_thread_port = router_thread_port
        self.peer_addresses = list()
        self.nodeid_send = NodeID()
        self.data_port = data_port
        self.ip = own_ip or self._detect_own_ip(introductionNodeIPAddress)  # address advertised to peers
        # loopback-only for local runs, every interface otherwise, so a wrong advertised IP can't break bind()
        self.bind_ip = "127.0.0.1" if self.ip == "127.0.0.1" else "*"
        self.is_main_node = is_main_node
        self.introduction_port = introduction_port  # heartbeat port of the introduction node
        self.routing_table = RoutingTable(self.id,self.heartbeat_thread_port,self.data_port,self.router_thread_port,self.ip,is_main_node)
        self.seqnNumber = 0
        self.introductionNodeIPAddress = introductionNodeIPAddress
        self.gossip_connections = {}
        self.seqnNumber_lock = threading.Lock()
        self.data_manager:DataManager = DataManager(nodes=[self.id],hash_fn="ketama")
        print(self.id,"is at",self.ip)
        self.context = zmq.Context()
        self.data_dealer_sockets = {}
        self.data_router_socket = self.context.socket(zmq.ROUTER)
        self.pub_socket = self.context.socket(zmq.PUB)
        self.model_manager:ModelManager = None
        self.gradient_manager = GradientManager()
        self.taking_part = False
        self.expected_batch_ids = None  # set once a manifest arrives
        self.current_manifest = None
        self.weights_sent_at = {}  # requester -> time we last sent it the weights

    @staticmethod
    def _detect_own_ip(introduction_ip:str) -> str:
        """
        The address other nodes can reach us on: loopback for a local run, otherwise the address of the
        network interface used to reach the introduction node (no packet is sent). Pass own_ip to override.
        """
        if introduction_ip in ("127.0.0.1", "localhost"):
            return "127.0.0.1"
        with _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM) as probe:
            probe.connect((introduction_ip, 9))
            return probe.getsockname()[0]

    def request_model_weights(self, timeout:float=60.0):
        """
        Finds the main node in the routing table (the node that announces itself as main in its
        heartbeats and gossip) and asks it for the initial model weights until they arrive.
        """
        print(f"{self.id} looking for the main node to request model weights")
        deadline = time.time() + timeout
        target_node_id = target_ip = data_port = None
        while target_node_id is None:
            with self.routing_table.lock:
                for node_id, info in self.routing_table.table.items():
                    if node_id != self.id and info.get("Main node") and info["Seqn Number"] % 2 == 0:
                        target_node_id, target_ip, data_port = node_id, info["IP"], info["Data Port"]
                        break
            if target_node_id is None:
                if self.stop_event.is_set() or time.time() > deadline:
                    raise TimeoutError(f"{self.id}: no main node found in the routing table after {timeout}s")
                time.sleep(0.5)

        dealer_socket = self.data_dealer_sockets.get(target_node_id)
        if not dealer_socket:
            try:
                dealer_socket = self.context.socket(zmq.DEALER)
                dealer_socket.setsockopt_string(zmq.IDENTITY, self.id)
                dealer_socket.connect(f"tcp://{target_ip}:{data_port}")
                self.data_dealer_sockets[target_node_id] = dealer_socket
                print(f"CM {self.id}: Connected DEALER socket to main node {target_node_id} at tcp://{target_ip}:{data_port}")
            except zmq.error.ZMQError as e:
                print(f"CM {self.id}: ZMQ Error connecting DEALER for model request: {e}")
                return
        while not self.model_manager.init_weights.is_set() and not self.stop_event.is_set():
            print("Requesting initial model weights")
            try:
                dealer_socket.send_string("hello")
            except zmq.error.Again:
                print(f"{self.id} failed to send 'hello' to {target_node_id}: socket not ready.")
            except zmq.error.ZMQError as e:
                print(f"{self.id} ZMQ Error sending 'hello' to {target_node_id}: {e}")
            self.model_manager.init_weights.wait(self.WEIGHT_RESEND_S)

    def _serialise_numpy_array(self,array:np.ndarray) -> TensorInfo:
        return TensorInfo(
            data = array.tobytes(),
            shape = list(array.shape),
            dtype = array.dtype.name,
        )


    def send_data_to_node(self, target_node_id: str, batches: List[List[Any]]) -> None:
        """
        Sends all batches for a target node, one by one.
        Args:
            target_node_id (str): The ID of the target node to send data to.
            batches (List[List[Any]]): All batches to be sent to this node.
        """
        target_info = self.routing_table.table.get(target_node_id)
        if not target_info:
            print(f"Target node {target_node_id} not found in routing table.")
            return

        for batch in batches:
            numpy_batch = []
            for item in batch:
                if not isinstance(item, np.ndarray):
                    if hasattr(item, 'cpu') and hasattr(item, 'numpy'):
                        numpy_batch.append(item.cpu().numpy())
                    elif hasattr(item, 'numpy'):
                        numpy_batch.append(item.numpy())
                    elif isinstance(item, (list, tuple)):
                        numpy_batch.append(np.array(item))
                    else:
                        print(f"Unsupported type {type(item)} within batch. Skipping.")
                        continue
                else:
                    numpy_batch.append(item)
            
            tensor_infos = [self._serialise_numpy_array(n) for n in numpy_batch]

            data_proto = Data(
                nodeUuid=self.id,
                timestamp=datetime.datetime.now().isoformat(),
                data_type=Data.DATA_CHUNK,
                tensors=tensor_infos
            )
        
            self.send_over_dealer(target_node_id,target_info,data_proto)

    def drop_peer(self, node_id:str) -> None:
        """Closes the data socket to a node that has left or died."""
        sock = self.data_dealer_sockets.pop(node_id, None)
        if sock is not None:
            sock.close(linger=0)

    def send_over_dealer(self, target_node_id, target_info, proto_message):
        dealer_socket = self.data_dealer_sockets.get(target_node_id)
        if not dealer_socket:
            target_ip = target_info["IP"]
            target_port = target_info["Data Port"]
            try:
                dealer_socket = self.context.socket(zmq.DEALER)
                dealer_socket.setsockopt_string(zmq.IDENTITY, self.id)
                dealer_socket.connect(f'tcp://{target_ip}:{target_port}')
                self.data_dealer_sockets[target_node_id] = dealer_socket
            except zmq.error.ZMQError as e:
                print(f"CM {self.id}: ZMQ Error connecting DEALER to {target_node_id}: {e}")
                return
        try:
            dealer_socket.send(proto_message.SerializeToString())
        except zmq.error.Again:
            print(f"{self.id} failed to send data to {target_node_id}: socket not ready.")
        except zmq.error.ZMQError as e:
            print(f"{self.id} ZMQ Error sending data to {target_node_id}: {e}")
            if target_node_id in self.data_dealer_sockets:
                self.data_dealer_sockets.pop(target_node_id).close()
    
    def sync_initial_weights(self,sender_identity:str):
        """
        Synchronizes all the model weights across the nodes in the routing table.
        This function will be called on different instances for different nodes:
            1. The first node to start will send its model weights to all other nodes.
            2. For all other nodes this method will return the model weights of the first node.
        Steps:
            - Iterate through the model which has been loaded
            - For each parameter, convert tensor to a list to add it into the protobuf message.
            - Send the protobuf message to all other nodes
            - If the node has no model, it will assume that the first node has the model and will wait for the model weights to be sent.
        """
        if self.model_manager is None:
            raise RuntimeError(f"{self.id} doesn't have a model")
        data_obj = Data()
        if self.model_manager.framework.lower() == "pytorch":
            current_state_dict = self.model_manager.model.state_dict()
            buffer = io.BytesIO()
            torch.save(current_state_dict, buffer)
            serialized_model_bytes = buffer.getvalue()
        
        elif self.model_manager.framework.lower() == "tensorflow":
            initial_tf_weights = self.model_manager.model.get_weights()
            serialized_model_bytes = pickle.dumps(initial_tf_weights)
        
        data_obj.nodeUuid = self.id
        data_obj.data_type = Data.MODEL_STATE
        data_obj.model_state_dict = serialized_model_bytes
        # time.sleep(0.5)
        serialized_data = data_obj.SerializeToString()
        target_info = self.routing_table.table.get(sender_identity)
        if not target_info:
            print(f"Target node {sender_identity} not found in routing table for weight sync.")
            return
        target_ip = target_info["IP"]
        target_port = target_info["Data Port"]
        dealer_socket = self.data_dealer_sockets.get(sender_identity)
        if not dealer_socket:
            try:
                dealer_socket = self.context.socket(zmq.DEALER)
                dealer_socket.setsockopt_string(zmq.IDENTITY, self.id)
                dealer_socket.connect(f'tcp://{target_ip}:{target_port}')
                self.data_dealer_sockets[sender_identity] = dealer_socket
            except zmq.error.ZMQError as e:
                print(f"CM {self.id}: ZMQ Error connecting DEALER for weight sync to {sender_identity}: {e}")
                return
        try:
            dealer_socket.send(serialized_data)
            # print(f"{self.id} sent model weights to {sender_identity}")
        except zmq.error.ZMQError as e:
            print(f"{self.id} ZMQ Error sending model weights to {sender_identity}: {e}")
    
    def _data_receiver_loop(self):
        self.data_router_socket.bind(f'tcp://{self.bind_ip}:{self.data_port}')
        poller = zmq.Poller()
        poller.register(self.data_router_socket, zmq.POLLIN)

        while not self.stop_event.is_set():
            socks = dict(poller.poll(1000))  # timeout so the loop notices stop_event
            if self.data_router_socket in socks and socks[self.data_router_socket] == zmq.POLLIN:
                try:
                    message_parts = self.data_router_socket.recv_multipart()
                    
                    sender_identity = message_parts[0].decode('utf-8')
                    protobuf_payload = message_parts[1]
                    self.routing_table.touch(sender_identity)

                    # Check for "hello" weight-sync request before protobuf parsing
                    try:
                        text = protobuf_payload.decode('utf-8')
                        if text.lower() == "hello":
                            if self.model_manager is None:
                                continue  # model not loaded yet, the requester retries
                            now = time.time()
                            if now - self.weights_sent_at.get(sender_identity, 0) < self.WEIGHT_RESEND_S:
                                continue  # a copy is probably still in flight
                            self.weights_sent_at[sender_identity] = now
                            print("Model weight request received", sender_identity)
                            self.sync_initial_weights(sender_identity)
                            continue
                    except UnicodeDecodeError:
                        pass  # Not a text message, proceed with protobuf parsing

                    received_data_proto = Data()
                    received_data_proto.ParseFromString(protobuf_payload)

                    if received_data_proto.data_type == Data.DATA_CHUNK:
                        self.data_manager.process_data_from_node(sender_identity, received_data_proto)
                        self._check_data_complete()
                    elif received_data_proto.data_type == Data.MODEL_STATE:
                        # Only the first copy counts. Later copies (answers to repeated hellos on a slow link)
                        # would overwrite the weights in place while training runs.
                        if self.model_manager is None or self.model_manager.init_weights.is_set():
                            continue
                        self.model_manager.process_weights_from_node(sender_identity, received_data_proto)
                        self.model_manager.init_weights.set()
                    elif received_data_proto.data_type == Data.GRADIENT:
                        self.gradient_manager.process_gradient_from_node(sender_identity=sender_identity,data_proto=received_data_proto)
                        
                except zmq.error.ZMQError as e:
                    if e.errno == zmq.EAGAIN:
                        continue
                    print(f"CM {self.id}: ZMQ Error in receiver loop: {e}")
                except Exception as e:
                    print(f"CM {self.id}: Error processing received message: {e}")

        # shutting down: flush pending sends for up to 1 s, then close
        self.data_router_socket.close(linger=0)
        for node_id in list(self.data_dealer_sockets):
            self.data_dealer_sockets.pop(node_id).close(linger=1000)

    def broadcast_manifest(self,manifest:DataManifest):
        print("broadcasting manifest",manifest.manifest_id[:8])
        try:
            # for node_id, node_info in self.routing_table.table.items():
            #     if node_id == self.id:
            #         continue
            #     else:
            #         print("Sending manifest to",node_id)
            #         self.pub_socket.bind(f'tcp://{node_info["IP"]}:{node_info["Heartbeat Port"]}')
            self.pub_socket.send_multipart([b"MANIFEST", manifest.SerializeToString()])
            print(f"Broadcasted manifest {manifest.manifest_id[:8]} to all nodes.")
        except zmq.error.ZMQError as e:
            print(f"Error broadcasting manifest: {e}")

    def chunk_and_send_data(self, data:Union[np.ndarray, List[Any], Any]) -> None:
        """
        This function is a wrapper for the DataManager.get_data_partitions method.
        Once partitioned it sends the data to all nodes in the routing table except itself.
        """
        manifest, distributed_batches = self.data_manager.get_data_partitions(data)
        manifest.source_node_id = self.id
        self._handle_manifest_message(manifest)
        self.broadcast_manifest(manifest)
        for node_id, batches in distributed_batches.items():
            if node_id != self.id:
                self.send_data_to_node(node_id, batches)
            else:
                for batch in batches:
                    tensor_infos = [self._serialise_numpy_array(item) for item in batch]
                    data_proto = Data(
                        nodeUuid=self.id,
                        timestamp=datetime.datetime.now().isoformat(),
                        data_type=Data.DATA_CHUNK,
                        tensors=tensor_infos
                    )
                    self.data_manager.process_data_from_node(self.id, data_proto)
                self.data_manager.wait_for_data.set()
        return self.data_manager.local_partition

            # self.gradient_manager.distributed_barrier.notify_all()
    
    def _check_data_complete(self) -> None:
        """Sets wait_for_data once every batch listed in the manifest for this node has arrived."""
        if self.expected_batch_ids is None:
            return
        if len(self.data_manager.local_partition) >= len(self.expected_batch_ids):
            self.data_manager.wait_for_data.set()

    def _handle_manifest_message(self, manifest) -> None:
        """Stores the manifest and works out whether this node takes part in training."""
        if self.current_manifest is not None and self.current_manifest.manifest_id == manifest.manifest_id:
            return  # manifests are re-broadcast periodically; ignore duplicates
        self.current_manifest = manifest

        assigned = manifest.partitions[self.id].batch_ids if self.id in manifest.partitions else []
        self.expected_batch_ids = set(assigned)
        taking_part = len(self.expected_batch_ids) > 0
        if taking_part:
            print(f"Node {self.id[:8]} is taking part with {len(self.expected_batch_ids)} batches.")
        else:
            print(f"Node {self.id[:8]} received manifest but has no batches assigned. Not taking part.")
        self.taking_part = taking_part
        with self.routing_table.lock:
            self.routing_table.table[self.id]["Taking part"] = taking_part
        # Covers both "data arrived before manifest" and "no data expected at all"
        self._check_data_complete()

    def _heartbeat_thread_broadcast(self):
        """
        Sends periodic heartbeat messages using a ZMQ PUB socket.
        These messages contain the node's UUID, current timestamp, sequence number,
        and its network configuration (ports, IP). The sequence number is incremented by 2.
        """
        self.pub_socket.bind(f'tcp://{self.bind_ip}:{self.heartbeat_thread_port}')
        # print("Broadcast thread started")
        try:
            while not self.stop_event.is_set():
                curr_time = time.time()
                with self.seqnNumber_lock:
                    current_seqn = self.seqnNumber
                self.nodeid_send.nodeUuid = self.id
                self.nodeid_send.timestep = curr_time
                self.nodeid_send.seqnNumber = current_seqn
                self.nodeid_send.heartbeatPort = self.heartbeat_thread_port
                self.nodeid_send.gossipPort = self.router_thread_port
                self.nodeid_send.nodeIP = self.ip
                self.nodeid_send.dataPort = self.data_port
                self.nodeid_send.all_reduce_step = self.gradient_manager.step_complete
                self.nodeid_send.all_reduce_phase = self.gradient_manager.all_reduce_phase
                self.nodeid_send.ready_for_barrier = self.gradient_manager.ready_for_barrier
                self.nodeid_send.participating = self.taking_part
                self.nodeid_send.is_main_node = self.is_main_node
                self.pub_socket.send_multipart([b"HEARTBEAT",self.nodeid_send.SerializeToString()])
                # Re-publish the manifest so nodes that joined or connected late still receive it.
                manifest = self.current_manifest
                if manifest is not None and manifest.source_node_id == self.id:
                    self.pub_socket.send_multipart([b"MANIFEST", manifest.SerializeToString()])
                with self.seqnNumber_lock:
                    # print("Sending out a heartbeat signal")
                    self.seqnNumber += 2
                    current_seqn = self.seqnNumber
                with self.routing_table.lock:
                    self.routing_table.table[self.id]["Seqn Number"] = current_seqn
                    self.routing_table.table[self.id]["Timestamp"] = curr_time
                time.sleep(np.random.randint(0,5))
        except Exception as e:
            print("Heartbeat thread error",e)
        finally:
            self.pub_socket.close(linger=0)
    
    def _scan_heartbeat_broadcast(self):
        """
        Listens for incoming heartbeat messages on a ZMQ SUB socket.
        It parses the received node information and updates its local routing table.
        It connects to the introduction node's heartbeat port to discover other nodes.
        """
        socket = self.context.socket(zmq.SUB)
        socket.setsockopt_string(zmq.SUBSCRIBE,"")
        connected = set()

        def connect_to(ip, port):
            if (ip, port) not in connected:
                socket.connect(f"tcp://{ip}:{port}")
                connected.add((ip, port))

        # Bootstrap from the introduction node. Every other peer is found through gossip.
        connect_to(self.introductionNodeIPAddress, self.introduction_port)
        print(f"Node {self.id[:8]} Scanner thread started, introduction node tcp://{self.introductionNodeIPAddress}:{self.introduction_port}")
        poller = zmq.Poller()
        poller.register(socket, zmq.POLLIN)
        try:
            while not self.stop_event.is_set():
                # subscribe to the heartbeat port of every live peer we have learned about
                with self.routing_table.lock:
                    peers = [(info["IP"], info["Heartbeat Port"]) for node_id, info in self.routing_table.table.items()
                             if node_id != self.id and info["Seqn Number"] % 2 == 0]
                for ip, port in peers:
                    connect_to(ip, port)
                if not poller.poll(1000):
                    continue
                message_parts = socket.recv_multipart()
                if len(message_parts) != 2:
                    print(f"Received unexpected number of message parts: {len(message_parts)}")
                    print(f"Full message received: {message_parts}")
                    continue # Skip to the next message
                    
                topic = message_parts[0]
                message = message_parts[1]
                if topic.decode() == "HEARTBEAT":
                    heartbeat_msg = NodeID()
                    heartbeat_msg.ParseFromString(message)
                    nodeUuid = heartbeat_msg.nodeUuid
                    timestep = time.time()
                    seqnNumber = heartbeat_msg.seqnNumber
                    request_thread_port = heartbeat_msg.gossipPort
                    nodeIP = heartbeat_msg.nodeIP
                    subscriber_thread_port = heartbeat_msg.heartbeatPort
                    data_port = heartbeat_msg.dataPort
                    self.routing_table.add_route(
                        node_id=nodeUuid,
                        timestamp=timestep,
                        seqn_number=seqnNumber,
                        request_port=request_thread_port,
                        heartbeat_port=subscriber_thread_port,
                        ip=nodeIP,
                        src="Scan",
                        data_port=data_port,
                        all_reduce_step=heartbeat_msg.all_reduce_step,
                        all_reduce_phase=heartbeat_msg.all_reduce_phase,
                        ready_for_barrier=heartbeat_msg.ready_for_barrier,
                        taking_part=heartbeat_msg.participating,
                        is_main_node=heartbeat_msg.is_main_node
                    )
                    self.data_manager._add_node(nodeUuid)
                elif topic.decode() == "MANIFEST":
                    manifest = DataManifest()
                    manifest.ParseFromString(message)
                    self._handle_manifest_message(manifest)
                # print(self.routing_table)
                # print(f"We have {len(self.routing_table.table)} values in the routing table")
        except Exception as e:
            print("Scanner thread error",e)
        finally:
            socket.close(linger=0)
    
    def _router_thread(self):
        """
        Operates as a ZMQ ROUTER socket to receive gossip messages from other DEALER sockets.
        It processes incoming routing table information from other nodes and updates its own
        routing table accordingly.
        """
        context = zmq.Context()
        socket = context.socket(zmq.ROUTER)
        nodes = NodeIDs()
        socket.bind(f'tcp://{self.bind_ip}:{self.router_thread_port}')
        # print("Router thread started")
        poller = zmq.Poller()
        poller.register(socket, zmq.POLLIN)
        try:
            while not self.stop_event.is_set():
                if not poller.poll(1000):  # timeout so the loop notices stop_event
                    continue
                peer_identity, nodes_recv = socket.recv_multipart()
                peer_identity = peer_identity.decode("utf-8")
                # print(int.from_bytes(peer_identity,byteorder="big"))
                # print("recieved a gossip message at",datetime.datetime.now())
                nodes.ParseFromString(nodes_recv)
                for node in nodes.nodeIds:
                    # print(f"got Node ID: {node.nodeUuid}")
                    # self.routing_table.add_route(node.nodeUuid,node.timestep,node.seqnNumber,node.gossipPort,node.heartbeatPort,node.nodeIP,"Router")
                    self.routing_table.add_route(
                        node_id=node.nodeUuid, 
                        timestamp=time.time(),  # local receive time, independent of the sender's clock
                        seqn_number=node.seqnNumber, 
                        request_port=node.gossipPort, 
                        heartbeat_port= node.heartbeatPort, 
                        ip=node.nodeIP, 
                        data_port=node.dataPort, 
                        src="Router", 
                        all_reduce_step=node.all_reduce_step, 
                        all_reduce_phase= node.all_reduce_phase, 
                        ready_for_barrier=node.ready_for_barrier,
                        taking_part=node.participating,
                        is_main_node=node.is_main_node
                    )

                    self.data_manager._add_node(node.nodeUuid)
                    with self.gradient_manager.distributed_barrier:
                        self.gradient_manager.distributed_barrier.notify_all()
                # print(f"We have {len(self.routing_table.table)} values in the routing table")
                # print(self.routing_table)
        except Exception as e:
            print("Router thread error",e)
        finally:
            socket.close(linger=0)
            context.term()
             
    def _gossip_thread(self):
        """
        Manages sending gossip messages to other known live nodes.
        It periodically sends its entire routing table (or a subset) to a random
        selection of peers. When the node is shutting down, it sends a final gossip
        message with an incremented (odd) sequence number to indicate its departure.
        """
        # print(f"Node {self.id[:8]} Gossip thread started")
        context = zmq.Context()
        self.gossip_dealer_sockets = {} 
        try:
            while not self.stop_event.is_set():
                self._send_gossip_message(context)
                waittime = np.random.randint(1,3)
                time.sleep(waittime)
        
            with self.routing_table.lock:
                self.routing_table.table[self.id]["Seqn Number"] += 1
                self.routing_table.table[self.id]["Timestamp"] = time.time()

            self._send_gossip_message(context) 
        except Exception as e:
            print(f"Node {self.id[:8]} Gossip thread error: {e}")
        finally:
            for socket in self.gossip_dealer_sockets.values():
                socket.close(linger=1000)  # give the departure message up to 1 s to go out
            context.term()

    def _send_gossip_message(self, context):
        """
        Constructs and sends a gossip message containing the node's current routing table.
        It attempts to send this message to all currently live peers in its routing table,
        creating new DEALER sockets if necessary.
        """
        nodes_to_send_proto = NodeIDs()
        with self.routing_table.lock:
            for node_id, info in self.routing_table.table.items():
                node_proto = NodeID()
                node_proto.nodeUuid = node_id
                node_proto.seqnNumber = info["Seqn Number"]
                node_proto.timestep = info["Timestamp"]
                node_proto.heartbeatPort = info["Heartbeat Port"]
                node_proto.gossipPort = info["Gossip Port"]
                node_proto.nodeIP = info["IP"]
                node_proto.dataPort = info["Data Port"]
                node_proto.all_reduce_step = info["All Reduce Step"]
                node_proto.all_reduce_phase = info["All Reduce Phase"]
                node_proto.ready_for_barrier = info["Ready for barrier"]
                node_proto.participating = info["Taking part"]
                node_proto.is_main_node = info["Main node"]
                nodes_to_send_proto.nodeIds.append(node_proto)
                # print("sending this over the gossip message for ", node_id ,self.gradient_manager.step_complete, self.gradient_manager.all_reduce_phase, self.gradient_manager.ready_for_barrier)
            now = time.time()
            live_peers = [
                peer_id for peer_id, info in self.routing_table.table.items()
                if peer_id != self.id and info["Seqn Number"] % 2 == 0 and now - info["Timestamp"] <= self.routing_table.STALE_AFTER
            ]
        # close sockets to peers that left or went silent (only this thread uses these sockets)
        for peer_id in [p for p in self.gossip_dealer_sockets if p not in live_peers]:
            self.gossip_dealer_sockets.pop(peer_id).close(linger=0)
        if not nodes_to_send_proto.nodeIds:
            return
        serialized_nodes_to_send = nodes_to_send_proto.SerializeToString()
        for target_node_id in live_peers:
            with self.routing_table.lock:
                target_info = self.routing_table.table.get(target_node_id)
                if not target_info:
                    continue
                target_ip = target_info["IP"]
                target_port = target_info["Gossip Port"]
            dealer_socket = self.gossip_dealer_sockets.get(target_node_id)
            if not dealer_socket:
                try:
                    dealer_socket = context.socket(zmq.DEALER)
                    dealer_socket.setsockopt_string(zmq.IDENTITY, self.id)
                    dealer_socket.connect(f'tcp://{target_ip}:{target_port}')
                    self.gossip_dealer_sockets[target_node_id] = dealer_socket
                    # print(f"Node {self.id[:8]} created new DEALER connection to {target_node_id[:8]} at {target_ip}:{target_port}")
                except zmq.error.ZMQError as e:
                    print(f"Node {self.id[:8]} ZMQ Error connecting DEALER to {target_node_id[:8]} ({target_ip}:{target_port}): {e}")
                
                    if target_node_id in self.gossip_dealer_sockets:
                        self.gossip_dealer_sockets.pop(target_node_id).close()
                    continue
            try:
                dealer_socket.send(serialized_nodes_to_send, flags=zmq.DONTWAIT)
            except zmq.error.Again:
                print(f"Node {self.id[:8]} DEALER to {target_node_id[:8]} is not ready to send yet (non-blocking). Will retry.")
            except zmq.error.ZMQError as e:
                print(f"Node {self.id[:8]} Error sending gossip to {target_node_id[:8]}: {e}. Closing socket.")
                dealer_socket.close()
                del self.gossip_dealer_sockets[target_node_id]
            except Exception as e:
                print(f"Node {self.id[:8]} Unexpected error sending gossip to {target_node_id[:8]}: {e}")

    def close_all_sockets(self):
        print(f"Node {self.id[:8]} closing all data DEALER sockets...")
        for target_node_id, socket in self.data_dealer_sockets.items():
            try:
                socket.close()
                print(f"Closed data DEALER socket to {target_node_id[:8]}")
            except Exception as e:
                print(f"Error closing data DEALER socket to {target_node_id[:8]}: {e}")
        self.data_dealer_sockets.clear()

        if hasattr(self, 'data_router_socket') and not self.data_router_socket.closed:
            self.data_router_socket.close()
            print("Closed data ROUTER socket.")
        if hasattr(self, 'context') and not self.context.closed:
            self.context.term()
            print("Terminated ZMQ context.")