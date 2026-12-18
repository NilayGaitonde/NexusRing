# NexusRing Internals — Threads, Flags & Synchronization Primitives

## Threads

| # | Thread | Started In | Runs | Purpose |
|---|--------|-----------|------|---------|
| 1 | `discovery_thread` | `Node.begin()` | `Node.discovery()` | Parent thread — spawns threads 2–6 and keeps the node alive via `while not stop_event.is_set()` loop. Daemon thread, so it dies when the main process exits. |
| 2 | `heartbeat_thread` | `Node.discovery()` | `CM._heartbeat_thread_broadcast()` | PUB socket. Broadcasts this node's identity (ID, ports, IP, seqn number, all-reduce status) every 0–5 seconds (random). Seqn number increments by 2 each time (even = alive). |
| 3 | `scan_heartbeat_thread` | `Node.discovery()` | `CM._scan_heartbeat_broadcast()` | SUB socket. Listens for heartbeats from other nodes, updates routing table. Also receives MANIFEST messages (data partition assignments) on the same PUB/SUB channel. Adds discovered nodes to the DataManager hash ring. |
| 4 | `router_thread` | `Node.discovery()` | `CM._router_thread()` | ROUTER socket. Receives gossip messages (full routing tables) from other nodes' DEALER sockets. Merges into local routing table. Adds discovered nodes to the DataManager hash ring. Notifies `distributed_barrier` on every gossip receive. |
| 5 | `gossip_thread` | `Node.discovery()` | `CM._gossip_thread()` | DEALER sockets (one per peer). Periodically sends this node's full routing table to all known live peers (1–3 second random interval). On shutdown, sends one final gossip with odd seqn number (= departing). |
| 6 | `data_receiver_thread` | `Node.discovery()` | `CM._data_receiver_loop()` | ROUTER socket on data port. Receives four types of messages: `DATA_CHUNK` (training data batches), `MODEL_STATE` (serialized model weights), `GRADIENT` (ring all-reduce chunks), and raw `"hello"` strings (weight-sync requests). |

**Shutdown:** `Node.shutdown()` waits 3 s so peers can finish the last round, sets `stop_event`, and joins the discovery thread, which joins threads 2–6. Every receive loop polls with a 1 s timeout so it notices `stop_event`. Sockets close with a bounded linger, so a gone peer can't block exit. The gossip thread sends a final message with an odd seqn number so peers drop this node at once instead of waiting 30 s.

---

## Flags & Booleans

| Flag | Location | Type | Default | Set To `True` | Set To `False` / Reset | Purpose |
|------|----------|------|---------|---------------|----------------------|---------|
| `hello_msg_recv` | `CommunicationManager` | `bool` | `False` | `CM._data_receiver_loop()` — when `MODEL_STATE` is received | Never | Gates the `while` loop in `request_model_weights()` that spams `"hello"` to Node1. **Redundant** — `init_weights` Event already does this job. The `while` loop now checks `self.model_manager.init_weights.is_set()` directly. |
| `taking_part` | `CommunicationManager` | `bool` | `False` | `CM._handle_manifest_message()` — when this node has >0 assigned batches | Never | Tracks whether this node has data and should participate in all-reduce. Broadcast via heartbeat and gossip. Also written to routing table entry `["Taking part"]`. |
| `is_main_node` | `Node` | `bool` | `False` | `Node.__init__()` — if `isMainNode == "True"` (string comparison) | Never | Determines if this node is the data source (calls `add_data()`) and whether it skips requesting weights from itself. |
| `ready_for_barrier` | `GradientManager` | `bool` | `False` | `Node.share_gradients()` — after sending a chunk and updating routing table | `Node.share_gradients()` — after barrier clears for that step | Signals to other nodes (via heartbeat/gossip) that this node has completed the current all-reduce step and is waiting at the barrier. |

---

## Threading Events (`threading.Event`)

| Event | Location | `.set()` Called In | `.wait()` Called In | `.clear()` Called In | Purpose |
|-------|----------|--------------------|---------------------|---------------------|---------|
| `stop_event` | `Node` | `Node.begin()` on KeyboardInterrupt; `Node.discovery()` on KeyboardInterrupt | All 5 background threads check `while not self.stop_event.is_set()` | Never (once set, stays set) | Global shutdown signal. When set, all threads exit their loops. |
| `init_weights` | `ModelManager` | `CM._data_receiver_loop()` — when `MODEL_STATE` arrives | `Node.add_model()` — non-main nodes block here until weights arrive | `Node.add_model()` — cleared at the start before requesting weights | Blocks non-main nodes in `add_model()` until they receive the initial model weights from Node1. |
| `wait_for_data` | `DataManager` | `CM._data_receiver_loop()` — when all expected batches received; `CM.chunk_and_send_data()` — for the main node's own partition | `Node.get_data()` — blocks until data is ready | Never | Blocks `get_data()` until this node has received all its assigned data batches (or the main node has processed its own). |
| `gradients_ready` | `GradientManager` | `GM.get_gradients()` — after flattening all model gradients | `process_gradient_from_node()` — checked via `.is_set()` to decide whether to buffer | Never cleared (set once per all-reduce round) | Gates gradient chunk processing. If a chunk arrives before local gradients are computed, it's buffered and replayed later via `replay_buffered_gradients()`. |

---

## Threading Locks & Conditions

| Primitive | Location | Type | Used In | Purpose |
|-----------|----------|------|---------|---------|
| `routing_table.lock` | `RoutingTable` | `threading.Lock()` | `RoutingTable.add_route()`, `RoutingTable.cleanup()`, `CM._heartbeat_thread_broadcast()`, `CM._gossip_thread()`, `CM._send_gossip_message()`, `Node.share_gradients()`, `GM.check_barrier_status()` | Protects the routing table dict from concurrent read/write across all threads. Every thread that touches `routing_table.table` acquires this lock first. |
| `seqnNumber_lock` | `CommunicationManager` | `threading.Lock()` | `CM._heartbeat_thread_broadcast()` | Protects the heartbeat sequence number counter. **Problem:** the lock is acquired once and held for the entire lifetime of the broadcast loop (the `while` is inside the `with`), so it's effectively never released. Other threads can never acquire it — but nothing else tries to, so it's harmless but pointless. |
| `distributed_barrier` | `GradientManager` | `threading.Condition()` | `Node.share_gradients()` — waits here after each reduce-scatter step; `CM._router_thread()` — notifies on every gossip receive | Synchronizes all-reduce steps across nodes. After a node sends its gradient chunk, it waits on this condition until `check_barrier_status()` confirms all participating nodes have reached the same step. The router thread notifies it whenever new gossip arrives (which may contain updated step info). Uses a 10-second timeout to avoid permanent blocking. |

---

## ZMQ Sockets

| Socket | Type | Location | Port | Bound/Connected | Purpose |
|--------|------|----------|------|-----------------|---------|
| `pub_socket` | `zmq.PUB` | `CommunicationManager` | `heartbeat_thread_port` | Bound | Broadcasts heartbeats (topic: `HEARTBEAT`) and manifests (topic: `MANIFEST`) |
| SUB socket (local var) | `zmq.SUB` | `CM._scan_heartbeat_broadcast()` | Connects to peers' heartbeat ports | Connected | Receives heartbeats and manifests. Subscribes to all topics (empty filter). |
| `data_router_socket` | `zmq.ROUTER` | `CommunicationManager` | `data_port` | Bound | Receives data chunks, model weights, gradients, and "hello" requests |
| `data_dealer_sockets[node_id]` | `zmq.DEALER` | `CommunicationManager` | Peers' data ports | Connected | Sends data chunks, model weights, gradients to specific nodes |
| ROUTER socket (local var) | `zmq.ROUTER` | `CM._router_thread()` | `router_thread_port` | Bound (own context) | Receives gossip messages |
| `gossip_dealer_sockets[node_id]` | `zmq.DEALER` | `CM._gossip_thread()` | Peers' gossip ports | Connected (own context) | Sends gossip (routing table) to specific peers |

**Note:** The router thread and gossip thread each create their own `zmq.Context()` instances, separate from the main `self.context`. This means `context.term()` in the heartbeat thread doesn't affect them.

---

## Routing Table Fields (per node entry)

Each entry in `routing_table.table[node_id]` is a dict with:

| Field | Type | Updated By | Purpose |
|-------|------|-----------|---------|
| `Timestamp` | `float` | Heartbeat broadcast, gossip, scanner | Last time this node was heard from |
| `Seqn Number` | `int` | Heartbeat broadcast (+=2), gossip on shutdown (+=1) | Even = alive, odd = departing. Higher number = newer info. |
| `Gossip Port` | `int` | Discovery | ROUTER port for receiving gossip |
| `Heartbeat Port` | `int` | Discovery | PUB port for heartbeat broadcast |
| `Data Port` | `int` | Discovery | ROUTER port for data/weights/gradients |
| `IP` | `str` | Discovery | Node's IP address |
| `All Reduce Step` | `int` | `share_gradients()`, heartbeat, gossip | Current step in the reduce-scatter loop (-1 = not started) |
| `All Reduce Phase` | `int` | `share_gradients()`, `_data_receiver_loop()` | 0=IDLE, 1=REDUCE_SCATTER, 2=ALL_GATHER, 3=COMPLETED, 4=ERROR |
| `Ready for barrier` | `bool` | `share_gradients()` | Whether this node is waiting at the barrier for the current step |
| `Taking part` | `bool` | `_handle_manifest_message()` | Whether this node has data and participates in all-reduce |

---

## Gradient Buffering Mechanism

When gradient chunks arrive from peers before the local node has computed its own gradients (i.e., `gradients_ready` is not set), the chunks are stored in `buffered_gradients` as `(sender_identity, data_proto)` tuples.

Once `get_gradients()` completes and `gradients_ready` is set, `replay_buffered_gradients()` is called in `Node.share_gradients()` (after `initialize_chunk_reduce_scatter()`). This replays all buffered chunks through `process_gradient_from_node()`, which now has the partial chunks initialized and can accumulate them properly.

This handles the race condition where faster nodes begin sending gradient chunks before slower nodes have finished their backward pass.

---

## All-Reduce Flow (Step by Step)

1. `usage.py` calls `Node.share_gradients(model)` after `loss.backward()` and before `optimizer.step()`.
2. The node waits (up to `timeout`) until every node in `manifest.nodes_taking_part` shows `Taking part` in the routing table. Fewer than 2 participants, or a node outside the list, returns immediately.
3. `GradientManager.begin_round()` flattens the gradients, splits them into N chunks, bumps `current_round` and replays chunks that peers sent for this round early.
4. Ring neighbours come from the sorted participant list. This node sends to `right_node_id` only.
5. **Reduce-scatter**, steps `0..N-2`: send chunk `(i - s) % N`. The receiver adds it to its own copy of that chunk. Before sending at step `s > 0`, the node waits until the step `s-1` chunk has arrived (`wait_for_step`). After the phase, node `i` owns the fully summed chunk `(i + 1) % N`.
6. **All-gather**, steps `0..N-2`: send chunk `(i + 1 - s) % N`. The receiver overwrites its copy. The first send waits for the last reduce-scatter chunk.
7. After the final all-gather chunk arrives, `finish_round()` joins the chunks, divides by N and writes the result into each parameter's `.grad`. The caller then runs `optimizer.step()`.

Each gradient message carries `phase`, `step` and `round` in `GradientMetadata`. Chunks from a later round are buffered, chunks from an earlier round are dropped. The old gossip-based barrier is no longer used. `check_barrier_status` remains in the code but nothing calls it.

All participants must take the same number of rounds. `Node.rounds_per_epoch()` returns the largest partition size in the manifest. A node that runs out of batches keeps joining the ring with `weight=0` (its `.grad` may be `None`) and still calls `optimizer.step()`, so its weights stay in sync. `usage.py` does this in `train_epoch(..., X=None)`.

**Weighted average.** `get_gradients()` builds the vector `[weight * grads..., weight]`. The extra element is reduced with the rest, so after the all-gather every node holds `sum(w_i * g_i)` and `sum(w_i)`, and `finish_round()` divides one by the other. `usage.py` uses the batch size as the weight. If every weight is 0 the gradients are set to zero. A node that stalls makes its peers raise `TimeoutError` after 60 s.

Run `python test_allreduce.py` to check the algorithm without sockets.

---

## Peer and Main-Node Discovery

- The scanner subscribes to the introduction node's heartbeat port (`introductionNodeIPAddress` and `introduction_port`, default 5555). It then subscribes to every live peer's heartbeat port as peers appear in the routing table through gossip.
- The main node announces itself with `is_main_node` in heartbeats and gossip (routing table field `Main node`). `request_model_weights()` looks that node up, so any node ID can be the main node and start order doesn't matter. It raises `TimeoutError` after 60 s if none appears.

## Node Failure Handling

- A node counts as dead when it left (odd seqn), disappeared from the routing table, or nothing has arrived from it (heartbeat, gossip or any data message) for `RoutingTable.STALE_AFTER` (30 s). Timestamps are set from the local clock when new information arrives, so clock differences between machines don't matter. `RoutingTable.is_alive()` does the check.
- `Node.share_gradients()` checks peers while it waits for each chunk. When a participant is gone it is added to `GradientManager.dead_nodes` (permanently), its data socket is closed, and the round restarts on a smaller ring. Every ring has a `ring_id` (CRC32 of the sorted node IDs) in the chunk metadata. Chunks from a different ring are buffered and dropped once the round is over.
- Gossip stops sending to stale peers and closes their sockets. With fewer than 2 nodes left, the local gradients are used unchanged.
- The dead node's data batches are not reassigned, so training continues on the remaining data.
- **Limitation:** if a node dies after contributing to a round but before every survivor has finished it, some survivors may finish that round with the dead node's gradients and others redo it without them. Their weights then differ slightly from that point on. Fixing this needs a commit step at the end of each round.

## Known Issues & Technical Debt

1. **`hello_msg_recv`** — Redundant with `init_weights` Event. The `request_model_weights()` loop now checks `self.model_manager.init_weights.is_set()` directly, making `hello_msg_recv` dead code.

2. **`seqnNumber_lock`** — Acquired once, never released during the broadcast loop's lifetime. The `while` loop is nested inside `with self.seqnNumber_lock`, so the lock is held forever. Doesn't cause bugs because nothing else contends for it, but it's misleading.

3. **Multiple ZMQ contexts** — The router thread and gossip thread create their own `zmq.Context()` instances. When the heartbeat thread calls `self.context.term()` on shutdown, it only terminates the main context. The other contexts may leak or cause hanging on exit.

