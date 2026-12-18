import time
import threading

class RoutingTable:
    """
    Manages the routing information for a single node in the NexusRing distributed system.
    It stores details about known nodes, including their UUIDs, timestamps of last contact,
    sequence numbers, and network addresses (IP, gossip, and heartbeat ports).
    The table is designed to handle dynamic updates and remove stale entries.

    Args:
            own_uuid (str): The unique identifier of the local node.
            heartbeat_port (int): The port used by the local node for heartbeat broadcasts.
            data_port (int): The port that will be used to send and accept data on
            request_port (int): The port used by the local node for gossip messages (ROUTER socket).
            ip (str): The IP address of the local node.
    """
    # A node whose entry hasn't advanced for this many seconds is treated as dead.
    # Heartbeats go out every 0-4 s, gossip every 1-3 s, and every data message also counts (touch()).
    STALE_AFTER = 30.0

    def __init__(self,own_uuid:str,heartbeat_port:int,data_port:int,request_port:int,ip:str,is_main_node:bool=False):
        """
        Initializes the RoutingTable for a given node.

        Args:
            own_uuid (str): The unique identifier of the local node.
            heartbeat_port (int): The port used by the local node for heartbeat broadcasts.
            data_port (int): The port that will be used to send and accept data on
            request_port (int): The port used by the local node for gossip messages (ROUTER socket).
            ip (str): The IP address of the local node.
        """
        self.my_uuid = own_uuid
        self.timestamp_creation = time.time()
        self.table = dict()
        self.table = {self.my_uuid:{"Timestamp":self.timestamp_creation,"Seqn Number":0000,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"Data Port":data_port,"IP":ip,"All Reduce Step":-1,"All Reduce Phase":0,"Ready for barrier":False,"Taking part": False,"Main node": is_main_node}}
        self.lock = threading.Lock()
    
    def add_route(self,node_id:str, timestamp:float, seqn_number:int, request_port: int, heartbeat_port:int, data_port:int, ip:str, all_reduce_step:int, all_reduce_phase:int, ready_for_barrier:bool, taking_part:bool=False, src:str="", is_main_node:bool=False) -> None:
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
            data_port (int): The port that will be used to send and accept data on
            ip (str): The IP address of the node.
            src (str): An optional string indicating the source of the update (for debugging).
        """
        # print(f"Adding {all_reduce_phase} {all_reduce_step} {ready_for_barrier}")
        with self.lock:
            if seqn_number % 2 == 1 and node_id != self.my_uuid:
                # closed connection
                self.table.pop(node_id, None)
            else:
                if node_id in self.table.keys():
                    # print(f"{node_id}|{seqn_number} {self.table[self.my_uuid]['Seqn Number']} and {timestamp} {self.table[self.my_uuid]['Timestamp']}") if src == "Router" else print("")
                    if seqn_number > self.table[node_id]["Seqn Number"]:
                        # print(f"Updating {node_id}: new {seqn_number} and {timestamp} from {src}")
                        self.table[node_id]={"Timestamp":timestamp,"Seqn Number":seqn_number,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"Data Port":data_port,"IP":ip,"All Reduce Step":all_reduce_step,"All Reduce Phase":all_reduce_phase, "Ready for barrier":ready_for_barrier,"Taking part": taking_part,"Main node": is_main_node}
                else:
                    self.table[node_id]={"Timestamp":timestamp,"Seqn Number":seqn_number,"Gossip Port":request_port,"Heartbeat Port":heartbeat_port,"Data Port":data_port,"IP":ip,"All Reduce Step":all_reduce_step,"All Reduce Phase":all_reduce_phase, "Ready for barrier":ready_for_barrier,"Taking part": taking_part,"Main node": is_main_node}

        # Remove the nodes that haven't been updated for a while
        # self.cleanup()
        
    def touch(self, node_id:str) -> None:
        """Records that a message just arrived from node_id. Any message proves the node is alive,
        so a link busy with gradients can't make a working node look dead."""
        with self.lock:
            info = self.table.get(node_id)
            if info is not None:
                info["Timestamp"] = time.time()

    def is_alive(self, node_id:str) -> bool:
        """True if the node is in the table, not departing (even seqn) and was heard from recently."""
        with self.lock:
            info = self.table.get(node_id)
            return info is not None and info["Seqn Number"] % 2 == 0 and (time.time() - info["Timestamp"]) <= self.STALE_AFTER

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
            output += f"{node}: Timestamp={self.table[node]['Timestamp']}| Seqn Number={self.table[node]['Seqn Number']}| Gossip Port={self.table[node]['Gossip Port']}| Heartbeat Port={self.table[node]['Heartbeat Port']}| Data Port={self.table[node]['Data Port']}| IP={self.table[node]['IP']} | All Reduce Step={self.table[node]['All Reduce Step']} | Taking part={self.table[node]['Taking part']}\n"
        output += f"=========================\n"
        return output