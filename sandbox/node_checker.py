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
from test_pb2 import NodeID
# import socket as sck

# port 5555

class InstructorNode:
    """
        This is to solve the gossip protocol error.
    """

class RoutingTable:
    def __init__(self,own_uuid):
        self.my_uuid = own_uuid
        self.timestamp_creation = time.time()
        self.table = dict()
        self.table = {self.my_uuid:{"Timestamp":self.timestamp_creation,"Seqn Number":0000}}
    
    def add_route(self,node_id:str, timestamp:float, seqn_number:int):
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
                    self.table[node_id]={"Timestamp":timestamp,"Seqn Number":seqn_number + 2}
                else:
                    pass
            else:
                self.table[node_id]={"Timestamp":timestamp,"Seqn Number":seqn_number + 2}

    def __repr__(self):
        output = f"Routing table for {self.my_uuid}\n"
        for node in self.table.keys():
            output += f"{node}: Timestamp={self.table[node]['Timestamp']}| Seqn Number={self.table[node]['Seqn Number']}\n"
        return output
class Node:
    def __init__(self):
        self.id = str(uuid.uuid4())
        self.heartbeat_thread_port = 5555
        self.peer_addresses = list()
        self.nodeid_send = NodeID()
        # self.nodeid_recieve = NodeID()
        self.routing_table = RoutingTable(self.id)
        self.seqnNumber = 0
        print(self.id)

    def heartbeat_thread_broadcast(self):
        """
            Implementation of a heartbeat protocol. Each node online will send heartbeat messages to a common port (5555 for us). The function will make a simple serialised object called NodeRow
            NodeRow is made up of the NodeID, the timestamp the message was sent on and the SeqnNumber.

        """
        context = zmq.Context()
        socket = context.socket(zmq.PUB)
        try:
            socket.bind(f'tcp://*:{self.heartbeat_thread_port}')
        except zmq.error.ZMQError as e:
            print(f"Error binding socket: {e}")
            socket.connect(f'tcp://localhost:{self.heartbeat_thread_port}')
        try:
            while True:
                self.nodeid_send.nodeUuid = self.id
                self.nodeid_send.timestep = time.time()
                self.nodeid_send.seqnNumber = self.seqnNumber
                socket.send(self.nodeid_send.SerializeToString())
                self.seqnNumber += 2
                time.sleep(1)
        except KeyboardInterrupt:
            print("Shutting down broadcasting thread...")
            self.seqnNumber += 1
            self.nodeid_send.nodeUuid = self.id
            self.nodeid_send.timestep = time.time()
            self.nodeid_send.seqnNumber = self.seqnNumber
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
        socket.connect(f'tcp://localhost:{self.heartbeat_thread_port}')
        try:
            while True:
                message = socket.recv()
                self.nodeid_send.ParseFromString(message)
                nodeUuid = self.nodeid_send.nodeUuid
                timestep = self.nodeid_send.timestep
                seqnNumber = self.nodeid_send.seqnNumber
                print(f"Recieved ID {nodeUuid} @ {timestep} with seqnNumber: {seqnNumber}")
                self.routing_table.add_route(node_id=nodeUuid,timestamp=timestep,seqn_number=seqnNumber)
                print(f"Node Ids:{self.routing_table.table.keys()}")
        except KeyboardInterrupt:
            print("Shutting down scanning heartbeat thread...")
            socket.close()
            context.term()
    

    def gossip(self):
        """
            With gossip we're creating a routing table for each node. The table will have the node's it's currently aware of, the time on which it was added to the current routing 
            table and a sequence number. With the sequence number we can identify which nodes are active and which are dead. For the active nodes, we'll increment the seqn number by 2 and for dead
            nodes by 1. A new row will be added/a particular route will be updated only if the seqn number is higher than the current seqn number and the seqn number is even and timestep is higher
            if the seqn number is odd we remove the row/route.
            This is a function to broadcast the table in the network. 
        """
        pass
    def discovery(self):
        print(f"Node ID: {self.id}")
        try:
            heartbeat_thread = threading.Thread(target=self.heartbeat_thread_broadcast)
            scan_heartbeat_thread = threading.Thread(target=self.scan_heartbeat_thread)
            heartbeat_thread.daemon = True
            scan_heartbeat_thread.daemon = True
            heartbeat_thread.start()
            scan_heartbeat_thread.start()
            heartbeat_thread.join()
            scan_heartbeat_thread.join()
        except KeyboardInterrupt:
            print("Shutting down...")
            sys.exit(0)

if __name__ == "__main__":
    node = Node()
    node.discovery()
