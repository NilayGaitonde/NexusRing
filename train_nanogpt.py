"""
Trains Karpathy's nanoGPT (the Shakespeare character model) with NexusRing, one node per machine.

Uses nanoGPT's own model.py, unchanged, from a clone, and the settings of its
config/train_shakespeare_char.py: 6 layers, 6 heads, 384 wide, context 256, dropout 0.2, bias off,
AdamW (lr 1e-3, betas 0.9/0.99, weight decay 0.1), warmup (100 steps, or 10% of ITERS if shorter),
cosine decay to 1e-4, grad clip 1.0.

Setup on every machine:
    git clone https://github.com/karpathy/nanoGPT.git ~/Documents/Projects/nanoGPT
On the main machine only (the data):
    python ~/Documents/Projects/nanoGPT/data/shakespeare_char/prepare.py

Run (same arguments as usage.py):
    python train_nanogpt.py <heartbeat_port> <router_port> <data_port> <introduction_ip> <is_main> <node_id> [min_nodes]
Two laptops:
    python train_nanogpt.py 5555 6000 7100 192.168.1.5 True  Node1 2     # main laptop
    python train_nanogpt.py 5555 6000 7100 192.168.1.5 False Node2       # other laptop

Data: the main node cuts train.bin into SHARDS contiguous pieces and NexusRing hands them out once.
Each node then samples random 256-character windows from its own pieces, like nanoGPT's get_batch.

Environment (defaults in brackets):
    NANOGPT_DIR  path of the nanoGPT clone [~/Documents/Projects/nanoGPT]
    ITERS        optimizer steps [200]; nanoGPT's full run is 5000
    BATCH        sequences per micro-batch [64]
    ACCUM        micro-batches added up on each node before every all-reduce [1]
    EVAL_EVERY   steps between validation checks on the main node [50]
"""
import math
import os
import pickle
import sys
import time
import warnings
import zlib

import numpy as np
import torch

warnings.filterwarnings("ignore")
NANOGPT_DIR = os.path.expanduser(os.environ.get("NANOGPT_DIR", "~/Documents/Projects/nanoGPT"))
sys.path.insert(0, NANOGPT_DIR)
from model import GPT, GPTConfig  # nanoGPT's model.py
from node import Node

ITERS = int(os.environ.get("ITERS", "200"))
BATCH = int(os.environ.get("BATCH", "64"))
ACCUM = int(os.environ.get("ACCUM", "1"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "50"))
EVAL_ITERS = 20
BLOCK = 256
VOCAB = 65  # shakespeare_char; checked against meta.pkl on the main node
SHARDS = 64
LR, MIN_LR, WEIGHT_DECAY, BETAS, GRAD_CLIP = 1e-3, 1e-4, 1e-1, (0.9, 0.99), 1.0
# nanoGPT warms up for 100 of its 5000 steps. Short runs warm up for 10% of ITERS so they still reach LR.
WARMUP = max(1, min(100, ITERS // 10))
DATA_DIR = os.path.join(NANOGPT_DIR, "data", "shakespeare_char")

node = Node(heartbeat_thread_port=int(sys.argv[1]), router_thread_port=int(sys.argv[2]),
            data_thread_port=int(sys.argv[3]), introductionNodeIPAddress=sys.argv[4],
            nodeID=sys.argv[6], isMainNode=sys.argv[5], own_ip=os.environ.get("NEXUSRING_IP"))
node.begin()
time.sleep(5)

torch.manual_seed(1337)
config = GPTConfig(n_layer=6, n_head=6, n_embd=384, block_size=BLOCK, bias=False, vocab_size=VOCAB, dropout=0.2)
model = GPT(config)
model = node.add_model(model, framework="pytorch", model_weights=model.state_dict())
device = torch.device(os.environ["GPT_DEVICE"]) if os.environ.get("GPT_DEVICE") else node.model_manager.device
model = model.to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"nanoGPT with {n_params:,} parameters on {device}; {4 * n_params / 2**20:.0f} MB of gradients per all-reduce")

val, itos = None, None
if node.is_main_node:
    with open(os.path.join(DATA_DIR, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    assert meta["vocab_size"] == VOCAB, meta["vocab_size"]
    itos = meta["itos"]
    train = np.fromfile(os.path.join(DATA_DIR, "train.bin"), dtype=np.uint16).astype(np.int64)
    val = torch.from_numpy(np.fromfile(os.path.join(DATA_DIR, "val.bin"), dtype=np.uint16).astype(np.int64))
    shards = [torch.from_numpy(s.copy()) for s in np.array_split(train, SHARDS)]
    print(f"{len(train):,} training tokens in {SHARDS} shards, {len(val):,} validation tokens")
    min_nodes = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    print(f"Waiting for {min_nodes} nodes")
    node.wait_for_nodes(min_nodes)
    node.add_data(iter([(s,) for s in shards]))  # each item is one batch holding one shard

local = [item[0] for item in node.get_data()]
local_tokens = sum(len(s) for s in local)
print(f"{len(local)} shards, {local_tokens:,} tokens on this node")
gen = torch.Generator().manual_seed(zlib.crc32(node.id.encode()))


def get_batch():
    """BATCH random windows from this node's shards, each shard picked in proportion to its length."""
    weights = torch.tensor([len(s) - BLOCK - 1 for s in local], dtype=torch.float)
    which = torch.multinomial(weights, BATCH, replacement=True, generator=gen)
    xs, ys = [], []
    for k in which.tolist():
        i = torch.randint(len(local[k]) - BLOCK - 1, (1,), generator=gen).item()
        xs.append(local[k][i:i + BLOCK])
        ys.append(local[k][i + 1:i + 1 + BLOCK])
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


@torch.no_grad()
def val_loss():
    model.eval()
    g = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(EVAL_ITERS):
        ix = torch.randint(len(val) - BLOCK - 1, (BATCH,), generator=g)
        x = torch.stack([val[i:i + BLOCK] for i in ix]).to(device)
        y = torch.stack([val[i + 1:i + 1 + BLOCK] for i in ix]).to(device)
        total += model(x, y)[1].item()
    model.train()
    return total / EVAL_ITERS


def get_lr(it):  # nanoGPT's schedule, with lr_decay_iters = ITERS
    if it < WARMUP:
        return LR * (it + 1) / (WARMUP + 1)
    ratio = min(1.0, (it - WARMUP) / max(1, ITERS - WARMUP))
    return MIN_LR + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (LR - MIN_LR)


def sync():
    if device.type == "mps":
        torch.mps.synchronize()


optimizer = model.configure_optimizers(WEIGHT_DECAY, LR, BETAS, device.type)
print(f"{ITERS} steps of {ACCUM} x {BATCH} sequences per node, all-reduce once per step, {WARMUP} warmup steps")
if val is not None:
    print(f"step 0: val loss {val_loss():.4f}")
compute_s = comm_s = 0.0
start = time.time()
for it in range(ITERS):
    for group in optimizer.param_groups:
        group["lr"] = get_lr(it)
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for _ in range(ACCUM if local else 0):  # a node without shards joins every all-reduce with weight 0
        x, y = get_batch()
        _, loss = model(x, y)
        (loss / ACCUM).backward()
        loss_sum += loss.item()
    sync()
    t1 = time.time()
    node.share_gradients(model, weight=ACCUM * BATCH if local else 0, timeout=300)  # weighted average across nodes
    t2 = time.time()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    compute_s += t1 - t0
    comm_s += t2 - t1
    if it % 10 == 0 or it == ITERS - 1:
        n = it + 1
        print(f"step {it}: train loss {loss_sum / ACCUM:.4f}, {1000 * (time.time() - start) / n:.0f} ms/step "
              f"(compute {1000 * compute_s / n:.0f}, all-reduce {1000 * comm_s / n:.0f}), lr {get_lr(it):.2e}", flush=True)
    if val is not None and ((it + 1) % EVAL_EVERY == 0 or it == ITERS - 1):
        print(f"step {it + 1}: val loss {val_loss():.4f}", flush=True)

total = time.time() - start
print(f"Done: {ITERS} steps in {total:.0f}s, {1000 * total / ITERS:.0f} ms/step, "
      f"all-reduce {100 * comm_s / total:.0f}% of the time")
if itos is not None:
    model.eval()
    torch.manual_seed(1)
    out = model.generate(torch.zeros((1, 1), dtype=torch.long, device=device), 300)
    print("Sample:\n" + "".join(itos[i] for i in out[0].tolist()))
print("FINAL WEIGHT CHECKSUM", sum(p.detach().cpu().double().sum().item() for p in model.parameters()))
node.shutdown()
