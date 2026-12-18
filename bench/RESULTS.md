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

## nanoGPT over Wi-Fi, two MacBook Air M1 (8 GB)

`train_nanogpt.py`, Shakespeare char config (10,745,088 parameters, 41 MB of gradients per all-reduce),
`BATCH=32 ACCUM=4 ITERS=50`, MPS on both laptops, same 5 GHz 802.11ax network.
Laptop A also ran Docker (Pi-hole, Immich Postgres and Redis); qBittorrent and Immich ML/server were stopped.
With them running, A swapped and stalled for over 300 s in one step.

| | Laptop A (Node1) | Laptop B (Node2) |
|---|---|---|
| Compute per step (4 × 32 sequences) | 4.6 s | 2.5 s |
| All-reduce per step, including waiting | 6.2 s | 8.4 s |
| Time per step | 10.9 s | 10.9 s |
| All-reduce share of the time | 56% | 77% |

- Validation loss 4.284 → 2.493 in 50 steps. Final weight checksums 4967.64271157577 and 4967.642712398442
  (relative difference 2e-10, float rounding on two GPUs).
- B's all-reduce includes about 2 s of waiting for A's slower compute. The network part is about 6.2 s:
  each laptop sends and receives 41 MB, so about 6.6 MB/s each way.
- Throughput: 256 sequences per 10.9 s step = 23 sequences/s for the pair. From the compute times alone,
  laptop B by itself would do about 51 sequences/s and laptop A about 28. **Over this Wi-Fi, two laptops
  were slower than laptop B alone**: the network costs more than the second GPU adds.

### Longer accumulation (`BATCH=32 ACCUM=16 ITERS=13`, after the warmup change)

13 steps of 512 sequences per laptop: about the same data as the 50-step run, with a quarter of the transfers.
The sample was still gibberish (final checksum 4978.092854702594). 13 weight updates are too few, however
large the batch: the number of optimizer steps limits learning more than the batch size does. Timing for
this run was not recorded.

For readable text, the model needs to reach a validation loss of about 1.6–1.7. nanoGPT's reference run
uses 5000 steps of 64 sequences (320,000 sequences) to reach 1.47. Our runs so far covered about 13,000.
Estimate: about 500 steps at `BATCH=32 ACCUM=4` over this Wi-Fi (about 1.5 h), or 25–45 min on laptop B
alone with nanoGPT's own train.py. These are estimates from nanoGPT's published runs, not measurements.

## Not measured yet

- The all-reduce microbenchmark over Wi-Fi, NexusRing against Gloo, to separate the link's speed from
  NexusRing's own overhead.
- A faster link between the laptops (Thunderbolt Bridge or Ethernet).
- Killing a rank mid-training.
