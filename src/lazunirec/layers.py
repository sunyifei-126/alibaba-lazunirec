"""Task-private attention projections and sparse SwiGLU experts."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class KV:
    keys: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor


class Projections(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.shared = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.adapters = nn.ModuleDict()
        for task, rank in (("retrieval", cfg.retrieval_rank), ("ranking", cfg.ranking_rank)):
            if rank:
                parts = nn.ModuleList()
                for _ in range(3):
                    low = nn.Linear(cfg.width, rank, bias=False)
                    high = nn.Linear(rank, cfg.width, bias=False)
                    nn.init.zeros_(high.weight)
                    parts.append(nn.Sequential(low, high))
                self.adapters[task] = parts
        self.heads = cfg.heads

    def forward(self, x, task=None):
        parts = self.shared(x).chunk(3, dim=-1)
        if task is not None and task in self.adapters:
            parts = [value + adapter(x) for value, adapter in zip(parts, self.adapters[task])]
        b, length, _ = x.shape
        return tuple(p.reshape(b, length, self.heads, -1).transpose(1, 2) for p in parts)


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.in_proj = nn.Linear(cfg.width, 2 * cfg.hidden, bias=False)
        self.out_proj = nn.Linear(cfg.hidden, cfg.width, bias=False)

    def forward(self, x):
        gate, up = self.in_proj(x).chunk(2, -1)
        return self.out_proj(F.silu(gate) * up)


class SparseExperts(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.experts = nn.ModuleList(SwiGLU(cfg) for _ in range(cfg.experts))
        self.private = nn.ModuleDict(
            {name: SwiGLU(cfg) for name in ("retrieval", "ranking")} if cfg.private_experts else {}
        )
        self.task = nn.Embedding(2, cfg.width)
        self.router = nn.Linear(3 * cfg.width, cfg.experts)
        self.top_k = cfg.top_k

    def forward(self, x, condition, task, valid):
        # Route only real tokens. No per-batch expert capacity or token dropping.
        flat = x[valid]
        ctx = condition[:, None, :].expand_as(x)[valid]
        tag = self.task.weight[int(task == "ranking")].expand_as(flat)
        logits = self.router(torch.cat([flat, ctx, tag], -1))
        scores, indices = logits.topk(self.top_k, dim=-1)
        weights = scores.softmax(-1)
        out = self.private[task](flat) if task in self.private else torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            token, slot = torch.where(indices == i)
            if token.numel():
                contributions = expert(flat[token]) * weights[token, slot, None]
                out = out.index_add(0, token, contributions)
        mixed = torch.zeros_like(x)
        mixed[valid] = out
        z = torch.logsumexp(logits, dim=-1).square().sum()
        return mixed, z


def isolated_attention(q, k, v, cache):
    """Each query sees all valid prefix keys plus exactly its own task key."""
    prefix_logits = q @ cache.keys.transpose(-1, -2)
    prefix_logits = prefix_logits.masked_fill(~cache.valid[:, None, None, :], -torch.inf)
    self_logits = (q * k).sum(-1, keepdim=True)
    weights = (torch.cat([prefix_logits, self_logits], -1) / math.sqrt(q.shape[-1])).softmax(-1)
    return weights[..., :-1] @ cache.values + weights[..., -1:] * v


class Block(nn.Module):
    def __init__(self, cfg, *, final=False):
        super().__init__()
        self.qkv = Projections(cfg)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.norm_attn = nn.LayerNorm(cfg.width)
        self.norm_ffn = nn.LayerNorm(cfg.width)
        self.prefix_ffn = None if final else SwiGLU(cfg)
        self.moe = SparseExperts(cfg)

    def residual(self, x, attention):
        return x + self.out(attention.transpose(1, 2).reshape_as(x))

    def prefix(self, x, valid):
        q, k, v = self.qkv(self.norm_attn(x))
        if self.prefix_ffn is None:
            # No later layer reads the final updated prefix. Only its K/V feed the tails.
            return x, KV(k, v, valid)
        length = x.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        allowed = causal[None, None] & valid[:, None, None, :]
        # Give invalid queries a self edge, then discard their outputs.
        allowed = allowed | (
            ~valid[:, None, :, None] & torch.eye(length, device=x.device, dtype=torch.bool)
        )
        states = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = self.residual(x, states)
        x = x + self.prefix_ffn(self.norm_ffn(x))
        return x.masked_fill(~valid[..., None], 0), KV(k, v, valid)

    def tail(self, x, cache, condition, task, valid):
        q, k, v = self.qkv(self.norm_attn(x), task)
        x = self.residual(x, isolated_attention(q, k, v, cache))
        update, z = self.moe(self.norm_ffn(x), condition, task, valid)
        return (x + update).masked_fill(~valid[..., None], 0), z
