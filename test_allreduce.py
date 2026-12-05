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
                cm.routing_table.add_route(other, 0.0, 2, 1, 1, 2, "127.0.0.1", -1, 0, False, True)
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
        nodes[node_id] = types.SimpleNamespace(id=node_id, framework="pytorch", communication_manager=cm)
    return ids, nodes


def run(n, rounds=3, delay_max=0.0):
    torch.manual_seed(0)
    ids, nodes = make_cluster(n, delay_max)
    models = {i: nn.Sequential(nn.Linear(7, 5), nn.ReLU(), nn.Linear(5, 3)) for i in ids}  # 58 params, not divisible by n
    errors = []

    def worker(node_id):
        try:
            for r in range(rounds):
                model = models[node_id]
                for p in model.parameters():
                    p.grad = torch.randn_like(p) * (1 + ids.index(node_id))
                results[node_id, r, "local"] = [p.grad.clone() for p in model.parameters()]
                Node.share_gradients(nodes[node_id], model, timeout=20)
                results[node_id, r, "reduced"] = [p.grad.clone() for p in model.parameters()]
        except Exception as e:
            errors.append((node_id, repr(e)))

    results = {}
    threads = [threading.Thread(target=worker, args=(i,)) for i in ids]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    for r in range(rounds):
        n_params = len(results[ids[0], r, "local"])
        for k in range(n_params):
            mean = sum(results[i, r, "local"][k] for i in ids) / n
            for i in ids:
                assert torch.allclose(results[i, r, "reduced"][k], mean, atol=1e-5), (n, r, i, k)
    print(f"ok: {n} nodes, {rounds} rounds, max delay {delay_max}s")


if __name__ == "__main__":
    for n in (2, 3, 4, 5):
        run(n)
    run(4, delay_max=0.05)
    print("all passed")
