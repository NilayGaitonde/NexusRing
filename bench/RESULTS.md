# NexusRing vs torch.distributed (Gloo)

All runs on one MacBook Air M1 (4 performance + 4 efficiency cores), 2 processes, loopback network.
torch 2.4.0, Gloo pinned to loopback (`GLOO_SOCKET_IFNAME=lo0`).

## All-reduce (`bench/bench_allreduce.py --local --world 2`)

Median time to all-reduce a float32 tensor across 2 ranks, including the averaging.
Bus bandwidth = 2 × (N−1)/N × size / time.

| Size | torch.distributed (Gloo) | NexusRing | NexusRing slower by |
|---|---|---|---|
| 1 MB | 0.8 ms (1230 MB/s) | 4.0 ms (248 MB/s) | 5× |
| 4 MB | 2.6 ms (1527 MB/s) | 15.3 ms (262 MB/s) | 6× |
| 16 MB | 7.5 ms (2121 MB/s) | 58.9 ms (271 MB/s) | 8× |
| 64 MB | 37.6 ms (1703 MB/s) | 239.4 ms (267 MB/s) | 6× |

NexusRing levels off at about 270 MB/s. Every chunk is copied to NumPy, serialized with protobuf,
sent through a ZeroMQ socket, received on another thread, deserialized and copied back into the model.
Gloo sends raw tensor memory from C++.

Pitfall: without `GLOO_SOCKET_IFNAME`, Gloo picked the Tailscale VPN interface (the hostname resolves to
it) and managed only 55 MB/s. The local launcher now sets loopback itself.

## Training ElementryGPT (832,896 parameters, 400 batches of 32 × 64 characters, 1 epoch)

Both on CPU with 2 threads per process (`OMP_NUM_THREADS=2`), since Gloo can't all-reduce MPS tensors.

| | DDP + Gloo, CPU | NexusRing, CPU | NexusRing, MPS |
|---|---|---|---|
| Steps per rank | 200 / 200 | 204 rounds (196 / 204 batches) | 204 rounds |
| Epoch time | 464 s | 472 s | 36 s |
| Time per step | 2.32 s | 2.31 s | 0.18 s |
| Held-out loss after 1 epoch (5.076 before) | 1.911 | 1.925 | 1.934 |
| Ranks end with identical weights | yes | yes | yes |

The model's gradients are 3.3 MB, so communication takes about 3 ms with Gloo and about 13 ms with
NexusRing, out of 2.3 s of CPU compute per step. At this size the communication gap doesn't matter.

NexusRing can train on the Apple GPU, because it moves gradients to CPU memory itself. On MPS it ran the
same epoch 13 times faster than DDP could on CPU. DDP on a Mac is limited to CPU tensors (Gloo); NCCL
needs NVIDIA GPUs.

The loss differences come from the data split. DDP gave each rank 200 batches in order; NexusRing hashed
them 196 / 204. They are not a quality difference.

## Not measured yet

- Two machines over Wi-Fi (commands in the script docstrings).
- A larger model, where communication starts to dominate.
- Killing a rank mid-training.
