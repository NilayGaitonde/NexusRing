"""
Character-level GPT based on the ElementryGPT architecture (~/Documents/Projects/ElementryGPT/model.py).

Same structure (token + position embeddings, pre-norm transformer blocks with multi-head attention
and a feed-forward layer, final LayerNorm, linear head), with these fixes:
- causal mask, so each position only sees earlier tokens
- softmax over the last dimension, scaled by the head size
- no torch.tensor(...) around the attention heads (it cut them out of the backward pass)
- LayerNorm(hidden_size) instead of LayerNorm(hidden_size, vocab_size), which set eps to the vocab size
- characters instead of words, so the vocabulary is fixed and small and every node can build it without the data
"""
import torch
from torch import nn
from torch.nn import functional as F

# Fixed vocabulary: the 128 ASCII characters. Anything else becomes "?".
VOCAB_SIZE = 128


def encode(text: str) -> torch.Tensor:
    return torch.tensor([ord(c) if ord(c) < VOCAB_SIZE else ord("?") for c in text], dtype=torch.long)


def decode(ids) -> str:
    return "".join(chr(int(i)) for i in ids)


class AttentionHead(nn.Module):
    def __init__(self, hidden_size, head_size, context_len, p):
        super().__init__()
        self.keys = nn.Linear(hidden_size, head_size, bias=False)
        self.queries = nn.Linear(hidden_size, head_size, bias=False)
        self.values = nn.Linear(hidden_size, head_size, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(context_len, context_len, dtype=torch.bool)))
        self.dropout = nn.Dropout(p)

    def forward(self, X):
        B, T, _ = X.shape
        k, q, v = self.keys(X), self.queries(X), self.values(X)
        scores = q @ k.transpose(-2, -1) / (k.shape[-1] ** 0.5)  # (B, T, T)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        weights = self.dropout(F.softmax(scores, dim=-1))
        return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, hidden_size, head_size, context_len, p):
        super().__init__()
        self.heads = nn.ModuleList([AttentionHead(hidden_size, head_size, context_len, p) for _ in range(n_head)])
        self.linear = nn.Linear(n_head * head_size, hidden_size)
        self.dropout = nn.Dropout(p)

    def forward(self, X):
        x = torch.cat([head(X) for head in self.heads], dim=-1)
        return self.dropout(self.linear(x))


class LinearForward(nn.Module):
    def __init__(self, hidden_size, p):
        super().__init__()
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.ReLU(),
            nn.Linear(4 * hidden_size, hidden_size),
            nn.Dropout(p),
        )

    def forward(self, X):
        return self.ff(X)


class Transformer(nn.Module):
    def __init__(self, hidden_size, head_size, n_head, context_len, p):
        super().__init__()
        self.mha = MultiHeadAttention(n_head, hidden_size, head_size, context_len, p)
        self.linear_forward = LinearForward(hidden_size, p)
        self.prenorm = nn.LayerNorm(hidden_size)
        self.postnorm = nn.LayerNorm(hidden_size)

    def forward(self, X):
        x = X + self.mha(self.prenorm(X))
        return x + self.linear_forward(self.postnorm(x))


class ElementryGPT(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, n_layers=4, context_len=64, hidden_size=128, num_heads=4, p=0.1):
        super().__init__()
        self.context_len = context_len
        self.lookup_table = nn.Embedding(vocab_size, hidden_size)
        self.positional_embeddings = nn.Embedding(context_len, hidden_size)
        self.transformer = nn.Sequential(*[
            Transformer(hidden_size, hidden_size // num_heads, num_heads, context_len, p) for _ in range(n_layers)
        ])
        self.layern = nn.LayerNorm(hidden_size)
        self.linear_head = nn.Linear(hidden_size, vocab_size)

    def forward(self, X, targets=None):
        B, T = X.shape
        x = self.lookup_table(X) + self.positional_embeddings(torch.arange(T, device=X.device))
        logits = self.linear_head(self.layern(self.transformer(x)))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.context_len:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, num_samples=1)], dim=1)
        return idx
