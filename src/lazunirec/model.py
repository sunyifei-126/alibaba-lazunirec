from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .config import Config
from .layers import KV, Block


@dataclass
class Context:
    layers: list[KV]
    condition: torch.Tensor
    trigger: torch.Tensor
    scenario: torch.Tensor


@dataclass
class Interests:
    vectors: torch.Tensor
    probability: torch.Tensor


def match(interests, items):
    """Eq. 15 for a shared [C,D] catalog or per-request [B,C,D] items."""
    products = interests.vectors @ items.transpose(-1, -2)
    return (interests.probability.unsqueeze(-1) * products).amax(1)


class LazUnirec(nn.Module):
    def __init__(self, side, cfg=None):
        super().__init__()
        self.cfg = cfg = cfg or Config()
        if side.ndim != 2 or not min(side.shape) or not torch.isfinite(side).all():
            raise ValueError("expected finite [catalog_size, feature_width] side vectors")
        self.register_buffer("side", F.pad(side.detach().clone().float(), (0, 0, 1, 0)))
        self.ids = nn.Embedding(len(side) + 1, cfg.width, padding_idx=0)
        self.attributes = nn.Linear(side.shape[1], cfg.width, bias=False)
        self.scenarios = nn.Embedding(cfg.scenarios, cfg.width)
        self.profile = nn.Linear(cfg.profile_dim, cfg.width)
        self.condition = nn.Linear(2 * cfg.width, cfg.width)
        self.token = nn.Linear(3 * cfg.width, cfg.width)
        self.item_out = nn.Linear(2 * cfg.width, cfg.width, bias=False)
        self.position = nn.Embedding(cfg.max_history, cfg.width)
        self.placeholder = nn.Parameter(torch.randn(cfg.width) * 0.02)
        self.queries = nn.Parameter(torch.randn(cfg.interests, cfg.width) * 0.1)
        self.blocks = nn.ModuleList(
            Block(cfg, final=i == cfg.layers - 1) for i in range(cfg.layers)
        )
        self.tail_norm = nn.LayerNorm(cfg.width)
        self.gate = nn.Linear(cfg.width, 1)
        self.predictor = nn.Linear(cfg.width, 2)

    def item_features(self, ids):
        return torch.cat([self.ids(ids), self.attributes(self.side[ids])], -1)

    def item_vectors(self, ids):
        return self.item_out(self.item_features(ids))

    def tokens(self, ids, scenario):
        return self.token(torch.cat([self.item_features(ids), self.scenarios(scenario)], -1))

    def encode(self, batch):
        """Construct one request-local, layer-wise history + trigger cache."""
        history, scenario = batch["history"], batch["scenario"]
        if history.shape[1] > self.cfg.max_history:
            raise ValueError("history exceeds max_history")
        position = torch.arange(history.shape[1], device=history.device)
        h = self.tokens(history, batch["history_scenario"]) + self.position(position)
        ids = batch["trigger"]
        g = torch.where(ids[:, None] != 0, self.tokens(ids, scenario), self.placeholder)
        condition = self.condition(
            torch.cat([self.profile(batch["profile"]), self.scenarios(scenario)], -1)
        )
        x = torch.cat([h, g[:, None]], 1)
        valid = torch.cat([history != 0, torch.ones_like(ids[:, None], dtype=torch.bool)], 1)
        layers = []
        for block in self.blocks:
            x, cached = block.prefix(x, valid)
            layers.append(cached)
        return Context(layers, condition, g, scenario)

    def _tail(self, ctx, x, valid, task):
        z = x.new_zeros(())
        for block, cache in zip(self.blocks, ctx.layers, strict=True):
            x, penalty = block.tail(x, cache, ctx.condition, task, valid)
            z = z + penalty
        return self.tail_norm(x), z

    def retrieve(self, ctx):
        x = ctx.trigger[:, None] + self.queries
        valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        x, z = self._tail(ctx, x, valid, "retrieval")
        return Interests(x, self.gate(x).squeeze(-1).softmax(1)), z

    def rank(self, ctx, candidates):
        x = self.tokens(candidates, ctx.scenario[:, None].expand_as(candidates))
        x, z = self._tail(ctx, x, candidates != 0, "ranking")
        return self.predictor(x).masked_fill(candidates.eq(0)[..., None], 0), z

    def forward(self, batch):
        ctx = self.encode(batch)
        interests, z1 = self.retrieve(ctx)
        ids = batch["candidates"]
        logits, z2 = self.rank(ctx, ids)
        n = ids.ne(0).sum() + ids.shape[0] * self.cfg.interests
        return {
            "logits": logits,
            "scores": match(interests, self.item_vectors(ids)),
            "negative_scores": match(interests, self.item_vectors(batch["negatives"])),
            "z": (z1 + z2) / (n * len(self.blocks)),
            "interests": interests,
        }

    @torch.no_grad()
    def search(self, interests, count, chunk=512):
        """Exact catalog top-k, with stable ascending catalog order for tied scores."""
        if count < 1 or chunk < 1:
            raise ValueError("count and chunk must be positive")
        b = len(interests.vectors)
        best = interests.vectors.new_empty((b, 0))
        ids = best.new_empty((b, 0), dtype=torch.long)
        for start in range(1, len(self.side), chunk):
            part = torch.arange(start, min(len(self.side), start + chunk), device=best.device)
            scores = torch.cat([best, match(interests, self.item_vectors(part))], 1)
            pool = torch.cat([ids, part.expand(b, -1)], 1)
            keep = scores.argsort(descending=True, stable=True)[:, :count]
            best, ids = scores.gather(1, keep), pool.gather(1, keep)
        return best, ids
