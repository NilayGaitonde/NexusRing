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
import zmq
import uuid
import numpy as np
import time
import threading
from nodes_pb2 import NodeID, NodeIDs
from requests import get
from typing import Union, Any, List
import random
from uhashring import HashRing
import json
import hashlib
import sys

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

class RoutingTable:
    """
    Manages the routing information for a single node in the NexusRing distributed system.
    It stores details about known nodes, including their UUIDs, timestamps of last contact,
    sequence numbers, and network addresses (IP, gossip, and heartbeat ports).
    The table is designed to handle dynamic updates and remove stale entries.

    Args:
            own_uuid (str): The unique identifier of the local node.
            heartbeat_port (int): The port used by the local node for heartbeat broadcasts.
            request_port (int): The port used by the local node for gossip messages (ROUTER socket).
            ip (str): The IP address of the local node.
    """
    def __init__(self,own_uuid:str,heartbeat_port:int,request_port:int,ip:str):
        """
        Initializes the RoutingTable for a given node.

        Args:
            own_uuid (str): The unique identifier of the local node.
            heartbeat_port (int): The port used by the local node for heartbeat broadcasts.
            request_port (int): The port used by the local node for gossip messages (ROUTER socket).
            ip (str): The IP address of the local node.
        """
        self.my_uuid = own_uuid
        self.timestamp_creation = time.time()
        self.table = dict()
        self.table = {self.my_uuid:{"Timestamp":self.timestamp_creation,"Seqn Number":0000,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"IP":ip}}
        self.lock = threading.Lock()
    
    def add_route(self,node_id:str, timestamp:float, seqn_number:int, request_port: int, heartbeat_port:int, ip:str,src:str="") -> None:
        """
        Adds a new node entry or updates an existing one in the routing table based on sequence numbers.
        A route is added/updated only if the received sequence number is higher than the current one for that node.
        Odd sequence numbers signify a node going offline, leading to its removal from the table.

        Args:
            node_id (str): The UUID of the node to add or update.
            timestamp (float): The timestamp when the update was sent by the node.
            seqn_number (int): The sequence number of the update.
            request_port (int): The gossip port of the node.
            heartbeat_port (int): The heartbeat port of the node.
            ip (str): The IP address of the node.
            src (str): An optional string indicating the source of the update (for debugging).
        """

        with self.lock:
            if seqn_number % 2 == 1 and node_id != self.my_uuid:
                # closed connection
                self.table.pop(node_id)
            else:
                if node_id in self.table.keys():
                    # print(f"{node_id}|{seqn_number} {self.table[self.my_uuid]['Seqn Number']} and {timestamp} {self.table[self.my_uuid]['Timestamp']}") if src == "Router" else print("")
                    if seqn_number > self.table[node_id]["Seqn Number"]:
                        # print(f"Updating {node_id}: new {seqn_number} and {timestamp} from {src}")
                        self.table[node_id]={"Timestamp":timestamp,"Seqn Number":seqn_number,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"IP":ip}
                else:
                    self.table[node_id]={"Timestamp":timestamp,"Seqn Number":seqn_number,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"IP":ip}

        # Remove the nodes that haven't been updated for a while
        self.cleanup()
        
    def cleanup(self):
        """
        Removes entries from the routing table that haven't been updated for a specified duration (60 seconds).
        This helps in maintaining an accurate list of live nodes.
        """
        nodes_to_remove = list()

        current_time = time.time()
        try:
            with self.lock:
                for row in self.table.keys():
                    if abs(self.table[row]["Timestamp"] - current_time) > 60:
                        print(f"Marking {row} as dead and removing. Last seen {abs(self.table[row]['Timestamp'] - current_time)}s")
                        nodes_to_remove.append(row)
                
                for row in nodes_to_remove:
                    self.table.pop(row)
        except Exception as e:
            print("There's an error with the cleanup",{e})

    def __repr__(self) -> str:
        output = f"Routing table for {self.my_uuid}\n=========================\n"
        for node in self.table.keys():
            output += f"{node}: Timestamp={self.table[node]['Timestamp']}| Seqn Number={self.table[node]['Seqn Number']}| Gossip Port={self.table[node]['Gossip Port']}| Heartbeat Port={self.table[node]['Heartbeat Port']}| IP={self.table[node]['IP']}\n"
        output += f"=========================\n"
        return output
class CommunicationManager:
    def __init__(self,stop_event:threading.Event,data_manager:DataManager,heartbeat_thread_port:int=5555,router_thread_port:int=6000,introductionNodeIPAddress:str="127.0.0.1",nodeID:str="Node1"):
        self.id = str(uuid.uuid4()) if nodeID is None else nodeID
        self.stop_event = stop_event
        self.heartbeat_thread_port = heartbeat_thread_port
        self.router_thread_port = router_thread_port
        self.peer_addresses = list()
        self.nodeid_send = NodeID()
        self.ip = get('https://api.ipify.org').content.decode('utf8') if introductionNodeIPAddress != "127.0.0.1" else introductionNodeIPAddress
        # self.nodeid_recieve = NodeID()
        self.routing_table = RoutingTable(self.id,self.heartbeat_thread_port,self.router_thread_port,self.ip)
        self.seqnNumber = 0
        self.introductionNodeIPAddress = introductionNodeIPAddress
        self.gossip_connections = {}
        self.seqnNumber_lock = threading.Lock()
        self.data_manager = data_manager
        print(self.id,"\n",self.ip)
    
    def _heartbeat_thread_broadcast(self):
        """
        Sends periodic heartbeat messages using a ZMQ PUB socket.
        These messages contain the node's UUID, current timestamp, sequence number,
        and its network configuration (ports, IP). The sequence number is incremented by 2.
        """
        context = zmq.Context()
        socket = context.socket(zmq.PUB)
        socket.bind(f'tcp://{self.ip}:{self.heartbeat_thread_port}')
        print("Broadcast thread started")
        try:
            with self.seqnNumber_lock:
                while not self.stop_event.is_set():
                    curr_time = time.time()
                    self.nodeid_send.nodeUuid = self.id
                    self.nodeid_send.timestep = curr_time
                    self.nodeid_send.seqnNumber = self.seqnNumber
                    self.nodeid_send.heartbeatPort = self.heartbeat_thread_port
                    self.nodeid_send.gossipPort = self.router_thread_port
                    self.nodeid_send.nodeIP = self.ip
                    socket.send(self.nodeid_send.SerializeToString())
                    with self.routing_table.lock:
                        print("Sending out a heartbeat signal")
                        self.seqnNumber += 2
                        self.routing_table.table[self.id]["Seqn Number"] = self.seqnNumber
                        self.routing_table.table[self.id]["Timestamp"] = curr_time
                    time.sleep(np.random.randint(0,5))
                print("Shutting down broadcasting thread")
                socket.close()
                context.term()
        except Exception as e:
            print("Shutting down broadcasting thread...",{e})
            socket.close()
            context.term()
    
    def _scan_heartbeat_broadcast(self):
        """
        Listens for incoming heartbeat messages on a ZMQ SUB socket.
        It parses the received node information and updates its local routing table.
        It connects to the introduction node's heartbeat port to discover other nodes.
        """
        context = zmq.Context()
        socket = context.socket(zmq.SUB)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        print("Scanner for broadcast thread started")
        if self.ip == self.introductionNodeIPAddress: # special case for testing
            predefined_nodes = [("127.0.0.1",self.heartbeat_thread_port+1 if self.heartbeat_thread_port < 5557 else self.heartbeat_thread_port-1)]
            # predefined_nodes = [("127.0.0.1",5555),("127.0.0.1",5556),("127.0.0.1",5557),("127.0.0.1",5558)]
            socket.connect(f'tcp://{self.ip}:{self.heartbeat_thread_port}')
            for ip, port in predefined_nodes:
                if port!=self.heartbeat_thread_port:
                    socket.connect(f'tcp://{ip}:{port}')
        else:
            socket.connect(f'tcp://{self.introductionNodeIPAddress}:{self.heartbeat_thread_port}')
        try:
            while not self.stop_event.is_set():
                message = socket.recv()
                self.nodeid_send.ParseFromString(message)
                nodeUuid = self.nodeid_send.nodeUuid
                timestep = time.time()
                seqnNumber = self.nodeid_send.seqnNumber
                request_thread_port = self.nodeid_send.gossipPort
                nodeIP = self.nodeid_send.nodeIP
                subscriber_thread_port = self.nodeid_send.heartbeatPort
                self.routing_table.add_route(node_id=nodeUuid,timestamp=timestep,seqn_number=seqnNumber,request_port=request_thread_port,heartbeat_port=subscriber_thread_port,ip=nodeIP,src="Scan")
                self.data_manager._add_node(nodeUuid)
                # print(self.routing_table)
                # print(f"We have {len(self.routing_table.table)} values in the routing table")
            print("Shutting down scanning heartbeat thread...")
            socket.close()
            context.term()
        except Exception as e:
            print("Shutting down scanning heartbeat thread...",{e})
            socket.close()
            context.term()
    
    def _router_thread(self):
        """
        Operates as a ZMQ ROUTER socket to receive gossip messages from other DEALER sockets.
        It processes incoming routing table information from other nodes and updates its own
        routing table accordingly.
        """
        context = zmq.Context()
        socket = context.socket(zmq.ROUTER)
        nodes = NodeIDs()
        socket.bind(f'tcp://{self.ip}:{self.router_thread_port}')
        print("Router thread started")
        try:
            while not self.stop_event.is_set():
                # print(f"In router thread: tcp://{self.ip}:{self.router_thread_port}")
                peer_identity, nodes_recv = socket.recv_multipart()
                peer_identity = peer_identity.decode("utf-8")
                # print(int.from_bytes(peer_identity,byteorder="big"))
                nodes.ParseFromString(nodes_recv)
                for node in nodes.nodeIds:
                    # print(f"got Node ID: {node.nodeUuid}")
                    self.routing_table.add_route(node.nodeUuid,node.timestep,node.seqnNumber,node.gossipPort,node.heartbeatPort,node.nodeIP,"Router")
                    self.data_manager._add_node(node.nodeUuid)
                print(self.routing_table)
            print("Shutting down router thread..")
            socket.close()
            context.term()
        except Exception:
            print("Shutting down thread")
             
    def _gossip_thread(self):
        """
        Manages sending gossip messages to other known live nodes.
        It periodically sends its entire routing table (or a subset) to a random
        selection of peers. When the node is shutting down, it sends a final gossip
        message with an incremented (odd) sequence number to indicate its departure.
        """
        print(f"Node {self.id[:8]} Gossip thread started")
        context = zmq.Context()
        self.gossip_dealer_sockets = {} 
        try:
            while not self.stop_event.is_set():
                self._send_gossip_message(context)
                time.sleep(random.randint(5, 15))
        
            with self.routing_table.lock:
                self.routing_table.table[self.id]["Seqn Number"] += 1
                self.routing_table.table[self.id]["Timestamp"] = time.time()

            self._send_gossip_message(context) 
        except Exception as e:
            print(f"Node {self.id[:8]} Gossip thread error: {e}")
        finally:
            for target_node_id, socket in self.gossip_dealer_sockets.items():
                print(f"Node {self.id[:8]} Closing DEALER socket to {target_node_id[:8]}")
                socket.close()
            context.term()
            print(f"Node {self.id[:8]} Shutting down gossip thread")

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
                nodes_to_send_proto.nodeIds.append(node_proto)
            live_peers = [
                peer_id for peer_id, info in self.routing_table.table.items()
                if peer_id != self.id and info["Seqn Number"] % 2 == 0
            ]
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
                    print(f"Node {self.id[:8]} created new DEALER connection to {target_node_id[:8]} at {target_ip}:{target_port}")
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
class GradientSharingManager:
    """
    Manages the gradient sharing process in a distributed system.
    It handles the collection of gradients from different nodes and aggregates them.
    """
    def __init__(self,):
        pass
    def collect_gradients(self):
        """
        Placeholder method for collecting gradients from nodes.
        """
        pass

    def aggregate_gradients(self):
        """
        Placeholder method for aggregating collected gradients.
        """
        pass
class Node:
    def __init__(self,heartbeat_thread_port:int=5555,router_thread_port:int=6000,introductionNodeIPAddress:str="127.0.0.1",nodeID:str="Node1",hash_fn:str="ketama"):
        """
        Represents a single node in the NexusRing distributed system.   
        Each node manages its own routing table, sends and receives heartbeat signals,
        and participates in a gossip protocol for disseminating node information.
        Args:
            heartbeat_thread_port (int): The port for sending and receiving heartbeat messages.
            router_thread_port (int): The port for the ROUTER socket used in gossip.
            introductionNodeIPAddress (str): The IP address of a known node to connect to initially.
            nodeID (str): A custom ID for the node. If None, a UUID will be generated.
            hash_fn (str): The hash function you want to use for data hashing. Default = ketama
        """
        self.id = str(uuid.uuid4()) if nodeID is None else nodeID
        self.stop_event = threading.Event()
        self.data_manager = DataManager(
            nodes=[self.id],
            hash_fn = hash_fn
        )
        self.discovery_manager = CommunicationManager(
            stop_event=self.stop_event,
            heartbeat_thread_port=heartbeat_thread_port,
            router_thread_port=router_thread_port,
            introductionNodeIPAddress=introductionNodeIPAddress,
            nodeID=self.id,
            data_manager=self.data_manager
        )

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
        print(f"Node ID: {self.id}")
        heartbeat_thread = threading.Thread(target=self.discovery_manager._heartbeat_thread_broadcast)
        scan_heartbeat_thread = threading.Thread(target=self.discovery_manager._scan_heartbeat_broadcast)
        router_thread = threading.Thread(target=self.discovery_manager._router_thread)
        gossip_thread = threading.Thread(target=self.discovery_manager._gossip_thread)
        heartbeat_thread.start()
        scan_heartbeat_thread.start()
        router_thread.start()
        gossip_thread.start()
        try:
            while not self.stop_event.is_set():
                time.sleep(1)
        except KeyboardInterrupt:
            print("Shutting down...")
            self.stop_event.set()
        finally:
            heartbeat_thread.join()
            scan_heartbeat_thread.join()
            router_thread.join()
            gossip_thread.join()
    
            

if __name__ == "__main__":
    # parser = argparse.ArgumentParser()
    # parser.add_argument("t","--Heartbeat port",help="Tell which heartbeat port to bind to",default="5555")
    # args = parser.parse_args()
    node = Node(heartbeat_thread_port=int(sys.argv[1]),router_thread_port=int(sys.argv[2]),introductionNodeIPAddress=sys.argv[3],nodeID=sys.argv[4])
    node.discovery()

    data = np.random.rand(100,100,10,100)
    # d = DataManager(nodes=["Node1","Node2","Node3","Node3"])
    # d.add_data(data)

"""
    ```python node_checker.py 5555 6000 127.0.0.1 Node1```
"""