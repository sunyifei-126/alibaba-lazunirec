import math
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from lazunirec import LazUnirec
from lazunirec.layers import KV, isolated_attention
from lazunirec.model import Interests, match


def test_isolated_attention_equals_explicit_dense_mask():
    b, h, t, p, d = 2, 3, 4, 5, 6
    q, k, v = [torch.randn(b, h, t, d, requires_grad=True) for _ in range(3)]
    pk, pv = [torch.randn(b, h, p, d, requires_grad=True) for _ in range(2)]
    valid = torch.tensor([[True, True, False, False, True], [False, False, False, False, True]])
    result = isolated_attention(q, k, v, KV(pk, pv, valid))
    mask = torch.cat(
        [valid[:, None].expand(-1, t, -1), torch.eye(t, dtype=torch.bool).expand(b, -1, -1)], 2
    )
    logits = q @ torch.cat([pk, k], 2).transpose(-1, -2) / math.sqrt(d)
    expected = logits.masked_fill(~mask[:, None], -torch.inf).softmax(-1) @ torch.cat([pv, v], 2)
    torch.testing.assert_close(result, expected)
    diff = torch.autograd.grad((result - expected).sum(), [q, k, v, pk, pv])
    assert all(g.abs().max() < 2e-6 for g in diff)


def test_causal_prefix_has_no_future_dependency(model, batch):
    example = {k: v[-1:].clone() for k, v in batch.items()}
    example["history"] = torch.tensor([[1, 2, 3, 4]])
    example["history_scenario"] = torch.tensor([[0, 1, 2, 1]])
    before = model.encode(example)
    example["history"][0, 3] = 31
    after = model.encode(example)
    for left, right in zip(before.layers, after.layers):
        torch.testing.assert_close(left.keys[:, :, :3], right.keys[:, :, :3])
    assert not torch.allclose(before.layers[-1].keys[:, :, -1], after.layers[-1].keys[:, :, -1])


def test_no_cross_candidate_or_retrieval_leakage(model, batch):
    ctx = model.encode(batch)
    ids = batch["candidates"]
    expected, _ = model.rank(ctx, ids)
    for i in range(ids.shape[1]):
        single, _ = model.rank(ctx, ids[:, i : i + 1])
        torch.testing.assert_close(single[:, 0], expected[:, i], atol=2e-6, rtol=2e-5)
    permutation = torch.randperm(ids.shape[1])
    actual, _ = model.rank(ctx, ids[:, permutation])
    torch.testing.assert_close(actual, expected[:, permutation])
    original = model(batch)
    batch["candidates"] = ids.roll(1, 1)
    batch["labels"].fill_(-1)
    torch.testing.assert_close(model(batch)["interests"].vectors, original["interests"].vectors)
    with torch.no_grad():
        model.queries[0].add_(torch.randn_like(model.queries[0]))
    torch.testing.assert_close(model(batch)["logits"], expected.roll(1, 1))


def test_empty_history_and_padding_invariance(model, batch):
    before = model(batch)
    batch["history"] = F.pad(batch["history"], (0, 5))
    batch["history_scenario"] = F.pad(batch["history_scenario"], (0, 5), value=2)
    after = model(batch)
    assert batch["history"][0].count_nonzero() == 0
    for name in ("logits", "scores"):
        assert torch.isfinite(after[name]).all()
        torch.testing.assert_close(before[name], after[name], atol=3e-6, rtol=2e-5)


def test_sparse_experts_equal_dense_reference(model):
    moe = model.blocks[0].moe
    x, context = torch.randn(2, 4, 16), torch.randn(2, 16)
    valid = torch.tensor([[True, True, True, False], [False, True, False, False]])
    actual, z = moe(x, context, "ranking", valid)
    task = moe.task.weight[1].expand_as(x)
    logits = moe.router(torch.cat([x, context[:, None].expand_as(x), task], -1))
    values, index = logits.topk(2, -1)
    weights = torch.zeros_like(logits).scatter(-1, index, values.softmax(-1))
    expected = moe.private["ranking"](x)
    for i, expert in enumerate(moe.experts):
        expected = expected + weights[..., i, None] * expert(x)
    torch.testing.assert_close(actual[valid], expected[valid])
    assert actual[~valid].count_nonzero() == 0
    torch.testing.assert_close(z, logits[valid].logsumexp(-1).square().sum())


def test_adapter_ownership(model, batch):
    out = model(batch)
    out["logits"].sum().backward()
    for layer in model.blocks:
        assert layer.qkv.shared.weight.grad.abs().sum() > 0
        for pair in layer.qkv.adapters["ranking"]:
            assert pair[1].weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in layer.qkv.adapters["retrieval"].parameters())
        assert all(p.grad is None for p in layer.moe.private["retrieval"].parameters())


def test_search_full_chunked_and_ties(model, batch):
    interests, _ = model.retrieve(model.encode(batch))
    values, ids = model.search(interests, 7, chunk=3)
    reference = match(interests, model.item_vectors(torch.arange(1, len(model.side))))
    expected, indices = reference.topk(7)
    torch.testing.assert_close(values, expected, atol=2e-6, rtol=1e-5)
    assert torch.equal(ids, indices + 1)
    zero = Interests(torch.zeros_like(interests.vectors), interests.probability)
    _, tied = model.search(zero, 100, chunk=5)
    assert tied[0].tolist() == list(range(1, len(model.side)))


def test_weighted_maximum_is_applied_before_reducing():
    interests = Interests(torch.eye(2)[None], torch.tensor([[0.9, 0.1]]))
    scores = match(interests, torch.tensor([[1.0, 4.0], [-1.0, -4.0]]))
    torch.testing.assert_close(scores, torch.tensor([[0.9, -0.4]]))


def test_disable_private_capacity(cfg, sample, batch):
    cfg = replace(cfg, retrieval_rank=0, ranking_rank=0, private_experts=False, layers=1)
    model = LazUnirec(sample[0].side, cfg)
    assert not model.blocks[0].qkv.adapters and not model.blocks[0].moe.private
    assert torch.isfinite(model(batch)["logits"]).all()


@pytest.mark.parametrize(
    "changes",
    [{"width": 15}, {"student_temp": 0}, {"experts": 1}, {"decay": 1}, {"kd_max": float("nan")}],
)
def test_config_rejects_invalid_values(cfg, changes):
    with pytest.raises(ValueError):
        replace(cfg, **changes)
