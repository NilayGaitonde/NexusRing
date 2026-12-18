"""
The same training run as train_gpt.py, with torch.distributed DistributedDataParallel (Gloo, CPU)
instead of NexusRing. Same model, seed, data selection, held-out set, batch size, learning rate and epochs.

One machine, 2 processes:
    python -m torch.distributed.run --nproc_per_node=2 bench/train_gpt_ddp.py

Two machines (every rank reads the text file, so both need it at GPT_DATA):
    python -m torch.distributed.run --nnodes=2 --node_rank=0 --nproc_per_node=1 \
        --master_addr=192.168.1.5 --master_port=29500 bench/train_gpt_ddp.py
    (node_rank=1 on the other machine)

Environment: GPT_DATA, GPT_BATCHES (400), GPT_EPOCHS (3), as in train_gpt.py.
"""
import os
import sys
import time
import warnings

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpt_model import ElementryGPT, encode, decode

warnings.filterwarnings("ignore")

DATA_PATH = os.path.expanduser(os.environ.get("GPT_DATA", "~/Documents/Projects/ElementryGPT/data/data.txt"))
N_BATCHES = int(os.environ.get("GPT_BATCHES", "400"))
N_EPOCHS = int(os.environ.get("GPT_EPOCHS", "3"))
BATCH_SIZE = 32
CONTEXT_LEN = 64
LR = 3e-3
EVAL_BATCHES = 20
PROMPT = "Holmes"

dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size()
device = torch.device("cpu")  # Gloo can't all-reduce MPS tensors

torch.manual_seed(0)
model = ElementryGPT(context_len=CONTEXT_LEN)
if rank == 0:
    print(f"ElementryGPT with {sum(p.numel() for p in model.parameters()):,} parameters, {world} ranks, DDP + Gloo on CPU")
ddp_model = DDP(model)  # broadcasts rank 0's weights to every rank


def make_sequences(ids):
    n = (len(ids) - 1) // CONTEXT_LEN
    windows = ids[: n * CONTEXT_LEN + 1].unfold(0, CONTEXT_LEN + 1, CONTEXT_LEN)
    return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()


with open(DATA_PATH, encoding="utf-8") as f:
    ids = encode(f.read())
split = int(len(ids) * 0.9)
X, Y = make_sequences(ids[:split])
keep = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[: N_BATCHES * BATCH_SIZE]
X, Y = X[keep], Y[keep]
hX, hY = make_sequences(ids[split:])
heldout = (hX[: EVAL_BATCHES * BATCH_SIZE], hY[: EVAL_BATCHES * BATCH_SIZE])

# Split by batch, like NexusRing does: each rank gets whole batches of BATCH_SIZE sequences.
batches = [(X[i:i + BATCH_SIZE], Y[i:i + BATCH_SIZE]) for i in range(0, len(X), BATCH_SIZE)]
local = batches[rank::world]
if rank == 0:
    print(f"{len(ids):,} characters, training on {len(X):,} sequences ({N_BATCHES} batches), "
          f"{len(heldout[0]):,} held-out sequences")
print(f"rank {rank}: {len(local)} local batches")


@torch.no_grad()
def heldout_loss():
    model.eval()
    total = 0.0
    for i in range(0, len(heldout[0]), BATCH_SIZE):
        _, loss = model(heldout[0][i:i + BATCH_SIZE], heldout[1][i:i + BATCH_SIZE])
        total += loss.item()
    model.train()
    return total / EVAL_BATCHES


optimizer = torch.optim.Adam(ddp_model.parameters(), lr=LR)
if rank == 0:
    print(f"Held-out loss before training: {heldout_loss():.3f}")
dist.barrier()
start = time.time()
for epoch in range(N_EPOCHS):
    g = torch.Generator().manual_seed(epoch)
    order = torch.randperm(len(local), generator=g).tolist()
    loss_sum = 0.0
    with ddp_model.join():  # lets ranks with fewer batches finish without hanging
        for i in order:
            x, y = local[i]
            optimizer.zero_grad()
            _, loss = ddp_model(x, y)
            loss.backward()   # DDP all-reduces (averages) the gradients here
            optimizer.step()
            loss_sum += loss.item()
    line = f"Epoch {epoch}: train loss {loss_sum / len(local):.3f} over {len(local)} batches, {time.time() - start:.0f}s"
    if rank == 0:
        line += f", held-out loss {heldout_loss():.3f}"
    print(line, flush=True)

if rank == 0:
    model.eval()
    torch.manual_seed(1)
    out = model.generate(encode(PROMPT).unsqueeze(0), 200)
    print(f"Sample: {decode(out[0].tolist())!r}")
print(f"rank {rank} FINAL WEIGHT CHECKSUM", sum(p.detach().double().sum().item() for p in model.parameters()))
dist.destroy_process_group()
