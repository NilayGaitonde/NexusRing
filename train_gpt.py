"""
Trains the character-level ElementryGPT (gpt_model.py) on the Sherlock Holmes text with NexusRing.

Same arguments as usage.py:
    python train_gpt.py <heartbeat_port> <router_port> <data_port> <introduction_ip> <is_main> <node_id> [min_nodes]

One machine, 2 nodes:
    python train_gpt.py 5555 6000 7100 127.0.0.1 True  Node1 2
    python train_gpt.py 5556 6001 7101 127.0.0.1 False Node2

Only the main node needs the text file. Settings, through environment variables:
    GPT_DATA     path to the text (default ~/Documents/Projects/ElementryGPT/data/data.txt)
    GPT_BATCHES  training batches split across the nodes (default 400)
    GPT_EPOCHS   epochs (default 3)
    GPT_DEVICE   force a device, e.g. cpu to compare with bench/train_gpt_ddp.py (default: what NexusRing picks)
"""
import os
import sys
import time
import warnings

import torch
from torch.utils.data import DataLoader, TensorDataset

from gpt_model import ElementryGPT, encode, decode
from node import Node

warnings.filterwarnings("ignore")

DATA_PATH = os.path.expanduser(os.environ.get("GPT_DATA", "~/Documents/Projects/ElementryGPT/data/data.txt"))
N_BATCHES = int(os.environ.get("GPT_BATCHES", "400"))
N_EPOCHS = int(os.environ.get("GPT_EPOCHS", "3"))
BATCH_SIZE = 32
CONTEXT_LEN = 64
LR = 3e-3
EVAL_BATCHES = 20
PROMPT = "Holmes"

node = Node(heartbeat_thread_port=int(sys.argv[1]), router_thread_port=int(sys.argv[2]),
            data_thread_port=int(sys.argv[3]), introductionNodeIPAddress=sys.argv[4],
            nodeID=sys.argv[6], isMainNode=sys.argv[5], own_ip=os.environ.get("NEXUSRING_IP"))
node.begin()
time.sleep(5)  # let discovery find the other nodes

torch.manual_seed(0)
model = ElementryGPT(context_len=CONTEXT_LEN)
print(f"ElementryGPT with {sum(p.numel() for p in model.parameters()):,} parameters")
model = node.add_model(model, framework="pytorch", model_weights=model.state_dict())
device = torch.device(os.environ["GPT_DEVICE"]) if os.environ.get("GPT_DEVICE") else node.model_manager.device
model = model.to(device)


def make_sequences(ids: torch.Tensor):
    """Non-overlapping windows of CONTEXT_LEN + 1 characters: input = first 64, target = last 64."""
    n = (len(ids) - 1) // CONTEXT_LEN
    windows = ids[: n * CONTEXT_LEN + 1].unfold(0, CONTEXT_LEN + 1, CONTEXT_LEN)
    return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()


heldout = None
if node.is_main_node:
    with open(DATA_PATH, encoding="utf-8") as f:
        ids = encode(f.read())
    split = int(len(ids) * 0.9)
    X, Y = make_sequences(ids[:split])
    gen = torch.Generator().manual_seed(0)
    keep = torch.randperm(len(X), generator=gen)[: N_BATCHES * BATCH_SIZE]
    X, Y = X[keep], Y[keep]
    hX, hY = make_sequences(ids[split:])
    heldout = (hX[: EVAL_BATCHES * BATCH_SIZE], hY[: EVAL_BATCHES * BATCH_SIZE])
    print(f"{len(ids):,} characters, training on {len(X):,} sequences ({N_BATCHES} batches), "
          f"{len(heldout[0]):,} held-out sequences")

    min_nodes = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    print(f"Waiting for {min_nodes} nodes")
    node.wait_for_nodes(min_nodes)
    node.add_data(iter(DataLoader(TensorDataset(X, Y), batch_size=BATCH_SIZE, shuffle=False)))

data = node.get_data()


@torch.no_grad()
def heldout_loss():
    model.eval()
    total = 0.0
    for i in range(0, len(heldout[0]), BATCH_SIZE):
        _, loss = model(heldout[0][i:i + BATCH_SIZE].to(device), heldout[1][i:i + BATCH_SIZE].to(device))
        total += loss.item()
    model.train()
    return total / EVAL_BATCHES


def sample(n_chars=200):
    model.eval()
    torch.manual_seed(1)
    out = model.generate(encode(PROMPT).unsqueeze(0).to(device), n_chars)
    model.train()
    return decode(out[0].tolist())


optimizer = torch.optim.Adam(model.parameters(), lr=LR)
if not data:
    print("This node has no data and is not taking part in the training")
else:
    rounds = node.rounds_per_epoch()
    print(f"{len(data)} local batches, {rounds} rounds per epoch")
    if heldout:
        print(f"Held-out loss before training: {heldout_loss():.3f}")
    print(f"Training on {device}")
    start = time.time()
    for epoch in range(N_EPOCHS):
        loss_sum, used = 0.0, 0
        batches = iter(data)
        for _ in range(rounds):
            optimizer.zero_grad()
            batch = next(batches, None)
            if batch is None:  # out of batches: join the round with weight 0
                node.share_gradients(model, weight=0)
            else:
                x, y = batch[0].to(device), batch[1].to(device)
                _, loss = model(x, y)
                loss.backward()
                node.share_gradients(model, weight=len(x))
                loss_sum += loss.item()
                used += 1
            optimizer.step()
        line = f"Epoch {epoch}: train loss {loss_sum / max(used, 1):.3f} over {used} batches, {time.time() - start:.0f}s"
        if heldout:
            line += f", held-out loss {heldout_loss():.3f}"
        print(line)
    print(f"Sample: {sample()!r}")
    print("FINAL WEIGHT CHECKSUM", sum(p.detach().cpu().double().sum().item() for p in model.parameters()))

node.shutdown()
