import threading
from datamanager import DataManager
from requests import get
from routingtable import RoutingTable
import time
import zmq

class DiscoveryManager:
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