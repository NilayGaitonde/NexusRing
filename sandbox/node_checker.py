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
TODO:
    - Implement routing table
    - Gossip protocol.
"""
import zmq
import sys
import uuid
import os
import time
import threading
from test_pb2 import NodeID, NodeIDs
import argparse
import socket as sck

class RoutingTable:
    def __init__(self,own_uuid,heartbeat_port,request_port,ip):
        self.my_uuid = own_uuid
        self.timestamp_creation = time.time()
        self.table = dict()
        self.table = {self.my_uuid:{"Timestamp":self.timestamp_creation,"Seqn Number":0000,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"IP":ip}}
    
    def add_route(self,node_id:str, timestamp:float, seqn_number:int, request_port: int, heartbeat_port:int, ip:str):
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
                    pass
            else:
                self.table[node_id]={"Timestamp":timestamp,"Seqn Number":seqn_number,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"IP":ip}

    def __repr__(self):
        output = f"Routing table for {self.my_uuid}\n=========================\n"
        for node in self.table.keys():
            output += f"{node}: Timestamp={self.table[node]['Timestamp']}| Seqn Number={self.table[node]['Seqn Number']}| Gossip Port={self.table[node]['Gossip Port']}| Heartbeat Port={self.table[node]['Heartbeat Port']}| IP={self.table[node]['IP']}\n"
        output += f"=========================\n"
        return output
class Node:
    def __init__(self,heartbeat_thread_port:int=5555,router_thread_port:int=6000,introductionNodeIPAddress:str="127.0.0.1"):
        self.id = str(uuid.uuid4())
        self.heartbeat_thread_port = heartbeat_thread_port
        self.router_thread_port = router_thread_port
        self.peer_addresses = list()
        self.nodeid_send = NodeID()
        self.ip = sck.gethostbyname(sck.gethostname())
        # self.nodeid_recieve = NodeID()
        self.routing_table = RoutingTable(self.id,self.heartbeat_thread_port,self.router_thread_port,self.ip)
        self.seqnNumber = 0
        self.introductionNodeIPAddress = introductionNodeIPAddress
        print(self.id)

    def heartbeat_thread_broadcast(self):
        """
            Implementation of a heartbeat protocol. Each node online will send heartbeat messages to a common port (5555 for us). The function will make a simple serialised object called NodeRow
            NodeRow is made up of the NodeID, the timestamp the message was sent on and the SeqnNumber.

        """
        context = zmq.Context()
        socket = context.socket(zmq.PUB)
        socket.bind(f'tcp://*:{self.heartbeat_thread_port}')
        try:
            while True:
                self.nodeid_send.nodeUuid = self.id
                self.nodeid_send.timestep = time.time()
                self.nodeid_send.seqnNumber = self.seqnNumber
                self.nodeid_send.heartbeatPort = self.heartbeat_thread_port
                self.nodeid_send.gossipPort = self.router_thread_port
                self.nodeid_send.nodeIP = self.ip
                socket.send(self.nodeid_send.SerializeToString())
                self.seqnNumber += 2
                time.sleep(1)
        except KeyboardInterrupt:
            print("Shutting down broadcasting thread...")
            self.seqnNumber += 1
            self.nodeid_send.nodeUuid = self.id
            self.nodeid_send.timestep = time.time()
            self.nodeid_send.seqnNumber = self.seqnNumber
            self.nodeid_send.gossipPort = self.router_thread_port
            self.nodeid_send.heartbeatPort = self.heartbeat_thread_port
            self.nodeid_send.nodeIP = self.ip
            socket.send(self.nodeid_send.SerializeToString())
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
        if self.ip == self.introductionNodeIPAddress: # special case for testing
            predefined_nodes = [("127.0.0.1",5555),("127.0.0.1",5556),("127.0.0.1",5557),("127.0.0.1",5558)]
            socket.connect(f'tcp://{self.ip}:{self.heartbeat_thread_port}')
            for ip, port in predefined_nodes:
                if port!=self.heartbeat_thread_port:
                    socket.connect(f'tcp://{ip}:{port}')
        else:
            socket.connect(f'tcp://{self.introductionNodeIPAddress}:{self.heartbeat_thread_port}')
        try:
            while True:
                message = socket.recv()
                self.nodeid_send.ParseFromString(message)
                nodeUuid = self.nodeid_send.nodeUuid
                timestep = self.nodeid_send.timestep
                seqnNumber = self.nodeid_send.seqnNumber
                request_thread_port = self.nodeid_send.gossipPort
                nodeIP = self.nodeid_send.nodeIP
                subscriber_thread_port = self.nodeid_send.heartbeatPort
                self.routing_table.add_route(node_id=nodeUuid,timestamp=timestep,seqn_number=seqnNumber,request_port=request_thread_port,heartbeat_port=subscriber_thread_port,ip=nodeIP)
                # print(self.routing_table)
        except KeyboardInterrupt:
            print("Shutting down scanning heartbeat thread...")
            socket.close()
            context.term()
    
    def router_thread(self):
        context = zmq.Context()
        socket = context.socket(zmq.ROUTER)
        socket.bind(f'tcp://{self.ip}:{self.router_thread_port}')
        nodes = NodeIDs()
        while True:
            peer_identity, nodes_recv = socket.recv_multipart()
            # peer_identity = peer_identity.decode("utf-8")
            print(peer_identity)
            nodes.ParseFromString(nodes_recv)
            for node in nodes.nodeIds:
                print(f"Node ID: {node}")
    
    def gossip_thread(self):
        context = zmq.Context()
        socket = context.socket(zmq.DEALER)
        socket.connect(f'tcp://{self.ip}:{self.router_thread_port}')
        while True:
            nodes = NodeIDs()
            for row in self.routing_table.table.keys():
                node = NodeID()
                node.nodeUuid = row
                node.seqnNumber = self.routing_table.table[row]["Seqn Number"]
                node.timestep = self.routing_table.table[row]["Timestamp"]
                node.heartbeatPort = self.routing_table.table[row]["Heartbeat Port"]
                node.gossipPort = self.routing_table.table[row]["Gossip Port"]
                node.nodeIP = self.routing_table.table[row]["IP"]
                nodes.nodeIds.append(node)
            socket.send(nodes.SerializeToString())
            time.sleep(1)

    def discovery(self):
        print(f"Node ID: {self.id}")
        # try:
        heartbeat_thread = threading.Thread(target=self.heartbeat_thread_broadcast)
        scan_heartbeat_thread = threading.Thread(target=self.scan_heartbeat_thread)
        router_thread = threading.Thread(target=self.router_thread)
        gossip_thread = threading.Thread(target=self.gossip_thread)
        heartbeat_thread.daemon = True
        scan_heartbeat_thread.daemon = True
        router_thread.daemon = True
        gossip_thread.daemon = True
        heartbeat_thread.start()
        scan_heartbeat_thread.start()
        router_thread.start()
        gossip_thread.start()
        heartbeat_thread.join()
        scan_heartbeat_thread.join()
        router_thread.join()
        gossip_thread.join()
        # except KeyboardInterrupt:
        #     print("Shutting down...")
        #     sys.exit(0)

if __name__ == "__main__":
    # parser = argparse.ArgumentParser()
    # parser.add_argument("t","--Heartbeat port",help="Tell which heartbeat port to bind to",default="5555")
    # args = parser.parse_args()
    print(f"Your IP address is: {sck.gethostbyname(sck.gethostname())}")
    node = Node(int(sys.argv[1]),int(sys.argv[2]), sys.argv[3])
    node.discovery()
