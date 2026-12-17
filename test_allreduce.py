"""
Checks the ring all-reduce in Node.share_gradients without any sockets.
Each fake node runs in its own thread and "sends" by calling the neighbour's
GradientManager directly. Run with:  python test_allreduce.py
"""
import threading
import types
import random
import time

import numpy as np
import torch
from torch import nn

from node import Node
from gradientmanager import GradientManager
from communicationmanager import CommunicationManager
from routingtable import RoutingTable


def make_cluster(n, delay_max=0.0):
    ids = [f"N{i}" for i in range(n)]
    manifest = types.SimpleNamespace(nodes_taking_part=ids)
    cms = {}
    for node_id in ids:
        cm = types.SimpleNamespace()
        cm.gradient_manager = GradientManager()
        cm.current_manifest = manifest
        cm.routing_table = RoutingTable(node_id, 1, 2, 3, "127.0.0.1")
        cm.routing_table.table[node_id]["Taking part"] = True
        for other in ids:
            if other != node_id:
                cm.routing_table.add_route(other, time.time(), 2, 1, 1, 2, "127.0.0.1", -1, 0, False, True)
        cm.drop_peer = lambda node_id: None
        cm._serialise_numpy_array = lambda a: CommunicationManager._serialise_numpy_array(None, a)
        cms[node_id] = cm

    def make_sender(sender_id):
        def send_over_dealer(target_id, target_info, proto):
            def deliver():
                time.sleep(random.uniform(0, delay_max))  # messages may be delayed
                cms[target_id].gradient_manager.process_gradient_from_node(sender_id, proto)
            if delay_max:
                threading.Thread(target=deliver).start()
            else:
                deliver()
        return send_over_dealer

    for node_id, cm in cms.items():
        cm.send_over_dealer = make_sender(node_id)
    nodes = {}
    for node_id, cm in cms.items():
        node = Node.__new__(Node)  # skip __init__, which would open sockets
        node.id, node.framework, node.communication_manager = node_id, "pytorch", cm
        nodes[node_id] = node
    return ids, nodes


def run(n, rounds=3, delay_max=0.0, die_after=None, weights=None):
    """
    die_after maps a node index to the number of rounds that node completes before it stops
    (0 = it never takes part). Dead nodes stop refreshing their heartbeat timestamp.
    weights maps (node index, round) to that node's weight, default 1. Weight 0 means "no data this
    round": the node's .grad is None and it must not influence the average.
    """
    die_after = die_after or {}
    weights = weights or {}
    torch.manual_seed(0)
    RoutingTable.STALE_AFTER = 1.5
    ids, nodes = make_cluster(n, delay_max)
    dead = set()
    stop_refresh = threading.Event()

    def refresher():  # stands in for the heartbeat thread of every live node
        while not stop_refresh.is_set():
            for node in nodes.values():
                table = node.communication_manager.routing_table
                with table.lock:
                    for node_id, info in table.table.items():
                        if node_id not in dead:
                            info["Timestamp"] = time.time()
            time.sleep(0.2)
    threading.Thread(target=refresher, daemon=True).start()
    for idx, k in die_after.items():
        if k == 0:
            dead.add(ids[idx])
    models = {i: nn.Sequential(nn.Linear(7, 5), nn.ReLU(), nn.Linear(5, 3)) for i in ids}  # 58 params, not divisible by n
    errors = []

    def worker(node_id):
        try:
            limit = die_after.get(ids.index(node_id), rounds)
            for r in range(min(rounds, limit)):
                model = models[node_id]
                w = weights.get((ids.index(node_id), r), 1.0)
                for p in model.parameters():
                    p.grad = torch.randn_like(p) * (1 + ids.index(node_id)) if w else None
                results[node_id, r, "local"] = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in model.parameters()]
                results[node_id, r, "weight"] = w
                nodes[node_id].share_gradients(model, timeout=20, weight=w)
                results[node_id, r, "reduced"] = [p.grad.clone() for p in model.parameters()]
            if limit < rounds:
                dead.add(node_id)
        except Exception as e:
            errors.append((node_id, repr(e)))

    results = {}
    threads = [threading.Thread(target=worker, args=(i,)) for i in ids if die_after.get(ids.index(i), rounds) > 0]
    [t.start() for t in threads]
    [t.join() for t in threads]
    stop_refresh.set()
    assert not errors, errors
    for r in range(rounds):
        # nodes that completed round r contributed to it (a node that dies before round r did not)
        members = [i for i in ids if (i, r, "reduced") in results]
        assert len(members) == len([x for x in range(n) if die_after.get(x, rounds) > r]), (r, members)
        n_params = len(results[members[0], r, "local"])
        for k in range(n_params):
            total = sum(results[i, r, "weight"] for i in members)
            mean = sum(results[i, r, "local"][k] * results[i, r, "weight"] for i in members) / total if total else torch.zeros_like(results[members[0], r, "local"][k])
            for i in members:
                assert torch.allclose(results[i, r, "reduced"][k], mean, atol=1e-5), (n, r, i, k)
    print(f"ok: {n} nodes, {rounds} rounds, max delay {delay_max}s, die_after={die_after}, weights={weights}")


if __name__ == "__main__":
    for n in (2, 3, 4, 5):
        run(n)
    run(4, delay_max=0.05)
    run(4, rounds=4, die_after={3: 1})   # a node dies between rounds
    run(4, rounds=3, die_after={2: 0})   # a node is dead before the first round starts
    run(5, rounds=4, die_after={1: 1, 4: 2})
    run(4, rounds=3, weights={(1, 0): 0.0, (2, 1): 3.0, (0, 1): 0.5})   # uneven weights, one node out of data
    run(4, rounds=3, weights={(i, 2): 0.0 for i in range(4)})           # nobody has data: gradients become zero
    run(3, rounds=3, weights={(1, 1): 0.0, (2, 1): 0.0}, die_after={0: 2})  # idle nodes plus a node that dies  # two nodes die at different times
    print("all passed")
