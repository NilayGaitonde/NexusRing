# NexusRing

NexusRing trains one PyTorch model on several machines at once, without a central server. Each node trains on its own share of the data. After every batch the nodes average their gradients with a ring all-reduce, so every node keeps the same weights.

- **Discovery:** nodes find each other through heartbeats and gossip. You only give each node the IP of one starting node.
- **Data:** the main node splits the dataset across the nodes with consistent hashing and sends each node its batches.
- **Training:** nodes with fewer batches keep joining each round with weight 0, so no data is dropped and the average stays correct.
- **Failures:** if a node dies, the others notice within about 30 s, drop it and carry on with a smaller ring.

The code was tested with 2 to 5 nodes on one Mac and with 2 MacBooks on the same Wi-Fi.

## Install

Python 3.11 and:

```
pip install "torch>=2.4" "torchvision>=0.16" pyzmq "protobuf>=4.25" uhashring numpy
```

`simplemlp.py` uses `v2.ToDtype(..., scale=True)`, which needs torchvision 0.16 or newer. Older versions fail on import.

All nodes must run the same commit, because the message format changes between versions.

## Run

```
python usage.py <heartbeat_port> <router_port> <data_port> <introduction_ip> <is_main> <node_id> [min_nodes]
```

| Argument | Meaning |
|---|---|
| `heartbeat_port` | Port for heartbeats (PUB socket). |
| `router_port` | Port for gossip messages. |
| `data_port` | Port for data, weights and gradients. |
| `introduction_ip` | IP of the main node. Use `127.0.0.1` when every node is on one machine. |
| `is_main` | `True` for exactly one node: it holds the model and the dataset. `False` for the rest. |
| `node_id` | Any unique name, such as `Node2`. |
| `min_nodes` | Main node only. How many nodes, including itself, to wait for before it splits the data. Default 1. |

Start the main node first. It waits until `min_nodes` nodes have joined, sends out the model and the data, and then everyone trains. Each node exits on its own when training ends.

**Avoid ports 5000 and 7000 on macOS.** AirPlay Receiver listens on them, and the node fails with `Address already in use`.

### One machine

Each node needs its own three ports:

```
python usage.py 5555 6000 7100 127.0.0.1 True  Node1 3
python usage.py 5556 6001 7101 127.0.0.1 False Node2
python usage.py 5557 6002 7102 127.0.0.1 False Node3
```

### Several machines

Put the machines on the same network. Guest and office Wi-Fi often block traffic between devices, so a home network or phone hotspot is safer.

1. Find the main machine's LAN IP, for example with `ipconfig getifaddr en0` on macOS. Below it is `192.168.1.5`.
2. Allow incoming connections on every machine (see [Firewall](#firewall)).
3. On the main machine:
   ```
   python usage.py 5555 6000 7100 192.168.1.5 True Node1 2
   ```
4. On each other machine, with the main machine's IP:
   ```
   python usage.py 5555 6000 7100 192.168.1.5 False Node2
   ```

The machines can use the same port numbers. A node joining from another machine expects the main node's heartbeat port to be 5555.

Each node detects its own LAN address and prints it as `Node2 is at 192.168.1.14`. If that address is wrong, for example because of a VPN, set it yourself with `NEXUSRING_IP=192.168.1.14 python usage.py ...`.

If you start the main node over SSH, run it inside `tmux` or `screen` so it survives a dropped connection.

### What a good run looks like

- Every node logs `all reduce round N completed with K nodes`. There is one round per batch of the largest partition, every epoch.
- Every epoch prints the loss, training accuracy and accuracy on 400 held-out samples.
- At the end every node prints `FINAL WEIGHT CHECKSUM`. On one machine the values are identical. On different machines they can differ in about the 8th significant digit, because each GPU rounds float32 slightly differently.

## Firewall

On macOS with the firewall enabled, other machines can't connect to a node until you allow its Python binary. Every machine in a multi-machine run needs this, because nodes connect to each other in both directions. A one-machine run (`127.0.0.1`) doesn't need it.

You do this once per Python binary, so again only if you switch to another Python or conda environment:

```
PY="$(python -c 'import os,sys;print(os.path.realpath(sys.executable))')"
sudo /usr/libexec/ApplicationFirewall/socketfilterfw --add "$PY"
sudo /usr/libexec/ApplicationFirewall/socketfilterfw --unblockapp "$PY"
```

Run it with the environment you train in activated. You can also click "Allow" in the dialog macOS shows the first time, but that dialog doesn't appear over SSH.

To check, start the main node and run this on another machine:

```
nc -vz 192.168.1.5 5555
```

On Linux, open the three ports if `ufw` or `firewalld` is active. On Windows, allow Python when Windows Defender Firewall asks.

## Tests

```
python test_allreduce.py
```

This runs the ring all-reduce for 2 to 5 nodes without sockets. It covers delayed messages, nodes dying mid-training, and nodes with uneven or zero weight. It should end with `all passed`.

## Using it in your own script

`usage.py` is the example. The parts that matter:

```python
node = Node(heartbeat_thread_port=5555, router_thread_port=6000, data_thread_port=7100,
            introductionNodeIPAddress="192.168.1.5", nodeID="Node2", isMainNode=False)
node.begin()
model = node.add_model(model, framework="pytorch", model_weights=model.state_dict())
if node.is_main_node:
    node.wait_for_nodes(2)
    node.add_data(iter(train_loader))
data = node.get_data()

for epoch in range(n_epochs):
    batches = iter(data)
    for _ in range(node.rounds_per_epoch()):
        optimizer.zero_grad()
        batch = next(batches, None)
        if batch is None:                 # this node ran out of batches
            node.share_gradients(model, weight=0)
        else:
            X, y = batch
            loss_fn(model(X), y).backward()
            node.share_gradients(model, weight=len(X))
        optimizer.step()                  # every node steps every round

node.shutdown()
```

`share_gradients` replaces each parameter's `.grad` with the weighted average across nodes. Every node must call it once per round, including nodes with no batch left.

## Known limitations

- Only PyTorch is supported for gradient sharing.
- Only the nodes present when training starts take part. A node that joins later can't get the data.
- A dead node's batches are not reassigned. If the main node dies, no other node can partition or send data.
- If a node dies in the middle of a round, the survivors can end up a tiny bit apart: some finish that round with its gradients and others redo it without them.
- On mixed hardware the weights drift apart very slowly through float rounding. Nothing resyncs them yet.

## More detail

- `DOCS.md`: module overview.
- `INTERNALS.md`: threads, sockets, the all-reduce algorithm and failure handling.
