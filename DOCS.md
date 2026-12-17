# NexusRing — Distributed Training Framework

## Overview

NexusRing is a decentralized, peer-to-peer distributed machine learning training framework written in Python. It enables multiple nodes (machines) to collaboratively train a shared model by partitioning data, synchronizing model weights, and aggregating gradients using a ring all-reduce algorithm — all without a centralized parameter server.

Nodes discover each other dynamically via heartbeat signals and a gossip protocol, communicate over ZeroMQ (ZMQ) sockets, and exchange structured messages serialized with Protocol Buffers (protobuf).

## Architecture

```
+-----------------------------------------------------------+
|                         Node                              |
|                                                           |
|  +------------------+  +-------------------------------+  |
|  |  ModelManager     |  |  CommunicationManager         |  |
|  |  - load model     |  |  - heartbeat (PUB/SUB)        |  |
|  |  - sync weights   |  |  - gossip (ROUTER/DEALER)     |  |
|  |  - apply grads    |  |  - data transfer (DEALER)     |  |
|  +------------------+  |  - manifest broadcast          |  |
|                         +-------------------------------+  |
|  +------------------+  +-------------------------------+  |
|  |  DataManager      |  |  GradientManager              |  |
|  |  - partition data  |  |  - ring all-reduce            |  |
|  |  - consistent hash|  |  - reduce-scatter phase       |  |
|  |  - batch mgmt     |  |  - distributed barrier        |  |
|  +------------------+  +-------------------------------+  |
|                                                           |
|  +-----------------------------------------------------+ |
|  |  RoutingTable                                         | |
|  |  - tracks all known nodes, ports, IPs, liveness       | |
|  |  - sequence-number-based consistency                  | |
|  +-----------------------------------------------------+ |
+-----------------------------------------------------------+
```


## Module Reference

### `node.py` — Node

The top-level orchestrator. Each running instance of the system creates one `Node`. It wires together all the managers and exposes the user-facing API.

Key responsibilities:
- Starts the discovery process (heartbeat, gossip, data receiver threads)
- Accepts a model via `add_model()` and delegates to `ModelManager`
- Accepts data via `add_data()` and delegates partitioning/distribution to `CommunicationManager` and `DataManager`
- Drives the ring all-reduce gradient sharing loop via `share_gradients()`
- Converts received data partitions into framework-native DataLoaders via `get_data()`

Main methods:

| Method | Description |
|---|---|
| `begin()` | Starts the discovery thread (heartbeat, gossip, data receiver) |
| `add_model(model, framework, model_weights, ...)` | Loads a model and synchronizes initial weights across nodes |
| `add_data(data)` | Partitions data using consistent hashing and distributes to all nodes |
| `share_gradients(model)` | Runs the reduce-scatter phase of ring all-reduce |
| `get_data()` | Blocks until data is received, then returns a framework-native DataLoader |
| `discovery()` | Internal — spawns all communication threads |
| `_compare_state_dicts(sd1, sd2, rtol, atol)` | Debug utility — compares two PyTorch state dicts element-wise within tolerance |

### `communicationmanager.py` — CommunicationManager

The networking backbone. Manages all ZMQ sockets and message passing between nodes.

Threads it runs:
- Heartbeat broadcast (`_heartbeat_thread_broadcast`): PUB socket that periodically publishes the node's identity, ports, IP, and all-reduce status.
- Heartbeat scanner (`_scan_heartbeat_broadcast`): SUB socket that listens for heartbeats from other nodes and updates the routing table. Also receives MANIFEST messages for data distribution.
- Router (`_router_thread`): ROUTER socket that receives gossip messages (full routing tables) from peers. Notifies the `distributed_barrier` condition on every gossip receive.
- Gossip (`_gossip_thread`): DEALER sockets that periodically send the local routing table to all known live peers. On shutdown, sends a final message with an odd sequence number to signal departure.
- Data receiver (`_data_receiver_loop`): ROUTER socket that handles incoming data chunks, model state dicts, gradient chunks, and raw `"hello"` weight-sync requests.

Key methods:

| Method | Description |
|---|---|
| `chunk_and_send_data(data)` | Partitions data via DataManager, broadcasts a manifest, and sends batches to target nodes |
| `send_data_to_node(target, batches)` | Serializes and sends batches to a specific node over a DEALER socket |
| `sync_initial_weights(sender)` | Serializes the model state dict and sends it to a requesting node |
| `request_model_weights()` | Sends repeated "hello" messages to the main node until initial weights arrive |
| `broadcast_manifest(manifest)` | Publishes a DataManifest protobuf over the PUB socket |
| `send_over_dealer(target, info, proto)` | Low-level: sends a serialized protobuf to a target node via DEALER |
| `_handle_manifest_message(manifest)` | Deserializes a manifest and sets up expected batch tracking for this node |
| `_serialise_numpy_array(array)` | Converts a NumPy array to a TensorInfo protobuf |
| `close_all_sockets()` | Gracefully closes all DEALER/ROUTER sockets and terminates the ZMQ context |


### `datamanager.py` — DataManager

Handles data partitioning and distribution using consistent hashing.

How it works:
1. Receives a data iterator (e.g., a PyTorch DataLoader).
2. Converts each batch to NumPy arrays.
3. Hashes each batch using SHA-256 and maps it to a node via `uhashring` (consistent hashing with the ketama algorithm).
4. Returns a `DataManifest` (protobuf) describing which batches go to which node, plus the actual partitioned batch data.

Key methods:

| Method | Description |
|---|---|
| `get_data_partitions(data_iterator)` | Partitions batches across nodes, returns a manifest and batch mapping |
| `process_data_from_node(source, proto)` | Deserializes received data chunks and appends to local partition |
| `_add_node(nodes)` | Adds a newly discovered node to the hash ring |
| `_get_batch_string(batch)` | Converts a batch to a string representation for hashing |
| `_get_row_string(row)` | Converts a single row to a string representation |
| `_consistent_hash_row_string(key)` | Hashes a string key via SHA-256 and returns the target node from the hash ring |

### `modelmanager.py` — ModelManager

Manages the ML model lifecycle. Framework-agnostic interface supporting PyTorch, TensorFlow, JAX, and MLX.

Key methods:

| Method | Description |
|---|---|
| `load_model(model_path, model_weights, force_device)` | Loads a model object or file, detects GPU availability |
| `find_gpus()` | Checks for CUDA, MPS, or framework-specific accelerators |
| `get_model_parameters()` | Returns the model's state dict / weights |
| `set_model_paramaters(params)` | Loads a state dict / weights into the model |
| `apply_gradients(gradients)` | Applies received gradients and runs an optimizer step |
| `process_weights_from_node(sender, proto)` | Deserializes a received model state dict and loads it into the local model |
| `get_weight_shapes()` | Returns a dict mapping parameter names to their NumPy shapes |
| `get_device()` | Returns the current device string (cuda/mps/cpu) |

### `gradientmanager.py` — GradientManager

Implements the ring all-reduce algorithm for distributed gradient aggregation.

How ring all-reduce works in this codebase:
1. After a backward pass, each node flattens all gradients into a single 1D array.
2. The array is split into N chunks (one per participating node).
3. In the reduce-scatter phase, each node sends one chunk to its right neighbor in the ring and receives one from its left neighbor. The received chunk is summed into the local partial aggregate. This repeats N-1 times.
4. A distributed barrier (using `threading.Condition`) ensures all nodes complete each step before moving to the next.
5. Gradient chunks that arrive before local gradients are computed are buffered and replayed once ready.

Key methods:

| Method | Description |
|---|---|
| `get_gradients(model, framework)` | Extracts and flattens all gradients from the model, sets `gradients_ready` event |
| `initialize_chunk_reduce_scatter(n)` | Splits the flattened gradient into N chunks |
| `choose_gradient_to_send(step, n, id)` | Determines which chunk to send at a given step in the ring |
| `process_gradient_from_node(sender, proto)` | Receives and accumulates a gradient chunk from another node; buffers if not ready |
| `replay_buffered_gradients()` | Replays any gradient chunks that arrived before local gradients were computed |
| `check_barrier_status(step)` | Checks if all participating nodes have reached the current step |
| `deserialize_numpy_array(tensor_info)` | Converts a TensorInfo protobuf back to a NumPy array |

### `routingtable.py` — RoutingTable

A thread-safe table tracking all known nodes in the network.

Each entry stores:
- Timestamp of last contact
- Sequence number (even = alive, odd = departing)
- Gossip port, heartbeat port, data port, IP
- All-reduce status (step, phase, barrier readiness, participation flag)

Key behaviors:
- Updates are accepted only if the incoming sequence number is higher than the stored one.
- An odd sequence number from a remote node triggers removal (graceful shutdown signal).
- A `cleanup()` method removes nodes not heard from in 60 seconds.

Key methods:

| Method | Description |
|---|---|
| `add_route(...)` | Adds or updates a node entry; removes node if sequence number is odd |
| `cleanup()` | Removes entries not heard from in 60+ seconds |


### `simplemlp.py` — Example Models

Contains sample PyTorch models used for testing:

- `PyTorchSimpleNN`: A minimal 2-layer MLP (input -> 50 -> output) with built-in optimizer and loss.
- `HandwritingRecogniser`: A CNN with conv layers, batch norm, a residual block, and a classification head. Designed for 28x28 grayscale images.
- `SimpleCNN`: A lighter CNN for 28x28 images with two conv+pool layers and a linear classifier. Uses no Softmax (designed for `nn.CrossEntropyLoss`).
- `NumSymDataset`: A custom PyTorch Dataset for loading symbol images from a directory using OpenCV.
- `accuracy()`: Computes classification accuracy between true and predicted labels.
- `train_epoch()`: Runs a single training step (forward, loss, backward, optimizer step).
- `training_loop()`: Runs multiple epochs of training with periodic logging.

### `lr.py` — LinearRegression

A simple NumPy-based linear regression implementation (gradient descent). Not directly integrated with the distributed system but included as a lightweight model example.

## Protocol Buffers

### `nodes.proto`

Defines the messages used for node discovery:

- `NodeID`: A single node's identity and status (UUID, timestamp, sequence number, ports, IP, all-reduce phase/step, participation flag, ready_for_barrier).
- `NodeIDs`: A list of `NodeID` messages, used in gossip exchanges.

### `data_sharing.proto`

Defines the messages used for data and model exchange:

- `TensorInfo`: Raw bytes + shape + dtype for a single tensor.
- `BatchList`: A list of batch ID strings.
- `DataManifest`: Describes a data distribution plan — which batches go to which nodes (as a map of node_id to BatchList), total count, source node, and participating nodes.
- `GradientMetadata`: Chunk index, chunk size, weight, and node count for gradient sharing.
- `Data`: The main envelope message. Contains a type enum (DATA_CHUNK, MODEL_STATE, GRADIENT, MANIFEST), tensor payloads, optional model state bytes (as raw bytes), gradient metadata, and sender info (nodeUuid, timestamp).

### `test.proto`

An earlier/alternative message design (`TrainingMessage`) that includes fields for parameters, gradients, sync, and control messages along with training metrics. Not actively used in the current codebase.

## Communication Patterns

### Node Discovery
```
Node A (PUB) --heartbeat--> Node B (SUB)
Node B (DEALER) --gossip--> Node A (ROUTER)
```
Heartbeats are broadcast periodically (0–5 second random interval). Gossip messages carry the full routing table so nodes transitively learn about the entire cluster.

### Data Distribution
```
Main Node --manifest--> All Nodes (via PUB/SUB)
Main Node --data chunks--> Target Nodes (via DEALER/ROUTER)
```
The main node partitions data, broadcasts a manifest, then sends each node its assigned batches. Each node tracks expected batch IDs from the manifest and signals `wait_for_data` when all arrive.

### Weight Synchronization
```
Worker Node --"hello"--> Main Node (via DEALER/ROUTER)
Main Node --model state dict--> Worker Node (via DEALER/ROUTER)
```
Non-main nodes repeatedly send "hello" messages to the main node until they receive the model state dict. The `init_weights` Event gates `add_model()` on worker nodes.

### Ring All-Reduce (Gradient Sharing)
```
Node 0 --chunk--> Node 1 --chunk--> Node 2 --chunk--> Node 0
         (reduce-scatter, N-1 steps with barrier sync)
```
Each node determines its left/right neighbors from the sorted list of participating nodes. After sending a chunk, it waits at the distributed barrier until all nodes reach the same step (verified via routing table gossip).

## Usage

Start nodes from the command line:

```bash
# Node 1 (main node)
python usage.py 5555 6000 7000 127.0.0.1 True Node1

# Node 2
python usage.py 5556 6001 7001 127.0.0.1 False Node2

# Node 3
python usage.py 5557 6002 7002 127.0.0.1 False Node3

# Node 4
python usage.py 5558 6003 7003 127.0.0.1 False Node4

# Node 5
python usage.py 5559 6004 7004 127.0.0.1 False Node5
```

Arguments: `heartbeat_port router_port data_port introduction_ip is_main_node node_id`

In code:

```python
from node import Node
from simplemlp import SimpleCNN
import torch
from torch import nn
from torch.utils.data import DataLoader

# Create node
node = Node(
    heartbeat_thread_port=5555,
    router_thread_port=6000,
    data_thread_port=7000,
    introductionNodeIPAddress="127.0.0.1",
    nodeID="Node1",
    isMainNode="True"
)
node.begin()

# Prepare model and data
model = SimpleCNN(num_classes=10)
test_loader = DataLoader(dummy_dataset, batch_size=2, shuffle=True)

# Load model (blocks on non-main nodes until weights arrive)
model = node.add_model(model, framework="pytorch", model_weights=model.state_dict())

# Main node distributes data
node.add_data(iter(test_loader))

# All nodes retrieve their partition as a DataLoader
data = node.get_data()

# Training loop with gradient sharing
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(n_epochs):
    for X, y in data:
        logits = model(X)
        loss = loss_fn(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        node.share_gradients(model)
```

**Note:** `usage.py` deletes any `Node*.pth` files on startup to prevent stale weight conflicts.

## Dependencies

- `zmq` (PyZMQ) — networking
- `protobuf` — message serialization
- `uhashring` — consistent hashing
- `numpy` — array operations
- `torch` (PyTorch) — ML framework (primary)
- `tensorflow` — ML framework (supported)
- `requests` — public IP detection (used when not on localhost)
- `cv2` (OpenCV) — image loading in NumSymDataset

## Sandbox

The `sandbox/` directory contains earlier prototypes:
- `node_checker.py`: An earlier monolithic version with Node, CommunicationManager, DataManager, and RoutingTable all in one file. Useful for understanding the evolution of the design.
- `partitioning.py`: A quick experiment with uhashring for consistent hashing behavior.
