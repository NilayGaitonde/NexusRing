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
"""
"""
Each node will have a routing table. In the routing table each node will sort the table based on the timestamp the message was sent. This timestamp will be able to tell us how far each node
is from our node (directly proportional where the older the timestamp the further the node). This subset of nodes will be it's neighbors. It will keep in touch with these neighbors. 
"""
import zmq
import sys
import uuid
import numpy as np
import os
import time
import threading
from test_pb2 import NodeID, NodeIDs
import argparse
import socket as sck
from requests import get
from typing import Union


class RoutingTable:
    def __init__(self,own_uuid,heartbeat_port,request_port,ip):
        self.my_uuid = own_uuid
        self.timestamp_creation = time.time()
        self.table = dict()
        self.table = {self.my_uuid:{"Timestamp":self.timestamp_creation,"Seqn Number":0000,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"IP":ip}}
    
    def add_route(self,node_id:str, timestamp:float, seqn_number:int, request_port: int, heartbeat_port:int, ip:str) -> None:
        """
            A new row will be added/a particular route will be updated only if the seqn number is higher than the current seqn number and the seqn number is even and timestep is higher
            if the seqn number is odd we remove the row/route.
        """
        if seqn_number % 2 == 1:
            # closed connection
            self.table.pop(node_id)
        else:
            if node_id in self.table.keys():
                if seqn_number > self.table[node_id]["Seqn Number"] and timestamp > self.table[node_id]["Timestamp"]:
                    self.table[node_id]={"Timestamp":timestamp,"Seqn Number":seqn_number,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"IP":ip}
            else:
                self.table[node_id]={"Timestamp":timestamp,"Seqn Number":seqn_number,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"IP":ip}

    def select_neighbours(self) -> list:
        """
            Take the routing table and sort it based on the timestamp. This sorting will hopefully get everything in an order and have the closest nodes with 
            least amounts of time to pick. Then I will only choose these nodes to send the rest of the routing table to in the hopes that these nodes can find their own neighbours in their
            routing table.
        """
        sorted_table = sorted(self.table.items(), key=lambda x: x[1]['Timestamp'])
        neighbours = []
        for i in range(1, len(sorted_table)):
            neighbours.append(sorted_table[i][0])
        return neighbours[:2]
    
    def share_with_neighbours(self) -> dict:
        """
            This function will remove the neighbours and the self node from the routing table and share the rest of it's routing table with each of the neighbour nodes.
            
            Returns:
                A dictionary of all the nodes to send to the neighbours. It will return the entire routing table if after removing the neighbours and the current node the 
                dictionary is empty
        """
        table_copy = self.table
        node_id = self.my_uuid
        neighbours = self.select_neighbours()
        

        for node in neighbours:
            table_copy.pop(node)
        
        table_copy.pop(node_id)

        if len(table_copy) == 0:
            return None

    def __repr__(self) -> str:
        output = f"Routing table for {self.my_uuid}\n=========================\n"
        for node in self.table.keys():
            output += f"{node}: Timestamp={self.table[node]['Timestamp']}| Seqn Number={self.table[node]['Seqn Number']}| Gossip Port={self.table[node]['Gossip Port']}| Heartbeat Port={self.table[node]['Heartbeat Port']}| IP={self.table[node]['IP']}\n"
        output += f"=========================\n"
        return output

class Node:
    def __init__(self,heartbeat_thread_port:int=5555,router_thread_port:int=6000,introductionNodeIPAddress:str="127.0.0.1",nodeID:str="Node1"):
        # self.id = str(uuid.uuid4())
        self.stop_event = threading.Event()
        self.id = nodeID
        self.heartbeat_thread_port = heartbeat_thread_port
        self.router_thread_port = router_thread_port
        self.peer_addresses = list()
        self.nodeid_send = NodeID()
        # self.ip = get('https://api.ipify.org').content.decode('utf8')
        self.ip = "127.0.0.1"
        # self.nodeid_recieve = NodeID()
        self.routing_table = RoutingTable(self.id,self.heartbeat_thread_port,self.router_thread_port,self.ip)
        self.seqnNumber = 0
        self.introductionNodeIPAddress = introductionNodeIPAddress
        self.gossip_connections = {}
        print(self.id)

    def heartbeat_thread_broadcast(self):
        """
            Implementation of a heartbeat protocol. Each node online will send heartbeat messages to a common port (5555 for us). The function will make a simple serialised object called NodeRow
            NodeRow is made up of the NodeID, the timestamp the message was sent on and the SeqnNumber.

        """
        context = zmq.Context()
        socket = context.socket(zmq.PUB)
        socket.bind(f'tcp://{self.ip}:{self.heartbeat_thread_port}')
        print("Broadcast thread started")
        try:
            while not self.stop_event.is_set():
                self.nodeid_send.nodeUuid = self.id
                self.nodeid_send.timestep = time.time()
                self.nodeid_send.seqnNumber = self.seqnNumber
                self.nodeid_send.heartbeatPort = self.heartbeat_thread_port
                self.nodeid_send.gossipPort = self.router_thread_port
                self.nodeid_send.nodeIP = self.ip
                socket.send(self.nodeid_send.SerializeToString())
                self.seqnNumber += 2
                time.sleep(np.random.randint(0,5))
            print("Shutting down broadcasting thread")
            socket.close()
            context.term()
        except Exception as e:
            print("Shutting down broadcasting thread...",{e})
            socket.close()
            context.term()
    
    def scan_heartbeat_thread(self):
        """
            Implementation of a heartbeat protocol. Each node online will send heartbeat messages to a common port (5555 for us).
            Each node will also scan the port 5555 for new nodes joining the network. This will simply store a list of all nodes it has found.
            This function is to implement the scanning of heartbeat messages on the port 5555.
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
                self.routing_table.add_route(node_id=nodeUuid,timestamp=timestep,seqn_number=seqnNumber,request_port=request_thread_port,heartbeat_port=subscriber_thread_port,ip=nodeIP)
                print(self.routing_table)
                # print(f"We have {len(self.routing_table.table)} values in the routing table")
            print("Shutting down scanning heartbeat thread...")
            socket.close()
            context.term()
        except Exception as e:
            print("Shutting down scanning heartbeat thread...",{e})
            socket.close()
            context.term()
    
    def router_thread(self):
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
                    self.routing_table.add_route(node.nodeUuid,node.timestep,node.seqnNumber,node.gossipPort,node.heartbeatPort,node.nodeIP)
                print(self.routing_table)
            print("Shutting down router thread..")
            socket.close()
            context.term()
        except Exception:
            print("Shutting down thread")
            
    
    def gossip_thread(self):
        print("Gossip thread started")
        context = zmq.Context()
        while not self.stop_event.is_set():
            self.send_gossip_message(context)
            time.sleep(np.random.randint(0,5))
        
        print("Shutting down gossip thread")
        # TODO: IMPLEMENT WHAT WILL HAPPEN ONCE A NODE DIES
        self.routing_table.table[self.id]["Seqn Number"] += 1
        self.send_gossip_message(context)
        for _,socket in set(self.gossip_connections.items()):
            print(socket)
            socket.close()
        context.term()

    def send_gossip_message(self, context):
        nodes = NodeIDs()
        all_gossip_nodes = set(self.routing_table.table.keys())
        active_gossip_connections = set(self.gossip_connections.keys())
        for row in self.routing_table.table.keys():
            node = NodeID()
            node.nodeUuid = row
            node.seqnNumber = self.routing_table.table[row]["Seqn Number"]
            node.timestep = self.routing_table.table[row]["Timestamp"]
            node.heartbeatPort = self.routing_table.table[row]["Heartbeat Port"]
            node.gossipPort = self.routing_table.table[row]["Gossip Port"]
            node.nodeIP = self.routing_table.table[row]["IP"]
            nodes.nodeIds.append(node)
                # time.sleep(1)
            
            
        for target_node in all_gossip_nodes:
            if target_node != self.id and target_node not in active_gossip_connections:
                target_ip = self.routing_table.table[row]["IP"]
                target_port = self.routing_table.table[row]["Gossip Port"]

                try:
                    socket = context.socket(zmq.DEALER)
                    socket.setsockopt_string(zmq.IDENTITY, self.id)
                    socket.connect(f'tcp://{target_ip}:{target_port}')
                    self.gossip_connections[target_node] = socket
                except zmq.error.ZMQError as e:
                    print(f"Error connecting DEALER to {target_node}: {e}")
                        # Clean up if connection failed
                    if target_node in self.gossip_connections:
                        self.gossip_connections[target_node].close()
                        del self.gossip_connections[target_node]
        if nodes.nodeIds:
            for targeted_node, socket in self.gossip_connections.items():
                try:
                    socket.send(nodes.SerializeToString(),flags = zmq.NOBLOCK)
                except zmq.error.Again:
                    print(f"DEALER to {targeted_node} is not ready to send yet.")
                except zmq.error.ZMQError as e:
                    print(f"Error sending gossip to {targeted_node}: {e}")
                        # Consider closing and removing the socket if it's consistently failing
                    socket.close()
                    del self.gossip_sockets[targeted_node]

    def discovery(self):
        print(f"Node ID: {self.id}")
        heartbeat_thread = threading.Thread(target=self.heartbeat_thread_broadcast)
        scan_heartbeat_thread = threading.Thread(target=self.scan_heartbeat_thread)
        router_thread = threading.Thread(target=self.router_thread)
        gossip_thread = threading.Thread(target=self.gossip_thread)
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
    # ip = get('https://api.ipify.org').content.decode('utf8')
    # print('Your public IP address is: {}'.format(ip))
    node = Node(int(sys.argv[1]),int(sys.argv[2]), sys.argv[3],sys.argv[4])
    node.discovery()
