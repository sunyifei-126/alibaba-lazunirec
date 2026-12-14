import math
from dataclasses import replace

import pytest
import torch

from lazunirec.losses import Evidence, distill, objective, ranking_loss, sampled_loss


def test_sampled_loss_excludes_other_positives_and_padding():
    pos = torch.tensor([[1.0, 2.0, 999.0], [0.0, 0.0, 0.0]], requires_grad=True)
    neg = torch.tensor([[0.0, 999.0], [1.0, 0.0]], requires_grad=True)
    values, active = sampled_loss(
        pos, neg, torch.tensor([[1, 1, 0], [0, 0, 0]]).bool(), torch.tensor([[1, 0], [0, 0]]).bool()
    )
    assert values[0].item() == pytest.approx(
        (math.log1p(math.exp(-1)) + math.log1p(math.exp(-2))) / 2
    )
    assert active.tolist() == [True, False]
    values.sum().backward()
    assert pos.grad[0, 2] == 0 and neg.grad[0, 1] == 0
    assert torch.isfinite(neg.grad).all()


def test_conditional_cvr_and_missing_click():
    logits = torch.zeros(1, 4, 2, requires_grad=True)
    labels = torch.tensor([[[1.0, 1.0], [1.0, -1.0], [0.0, -1.0], [-1.0, -1.0]]])
    loss, _ = ranking_loss(logits, labels, torch.ones(1, 4, dtype=torch.bool))
    assert loss.item() == pytest.approx(2 * math.log(2))
    loss.sum().backward()
    assert logits.grad[0, 1:, 1].count_nonzero() == 0
    assert logits.grad[0, 3].count_nonzero() == 0
    assert logits.grad[0, 0, 1] < 0


def test_distillation_is_teacher_to_student_and_detached():
    teacher = torch.tensor([[2.0, 0.0, 100.0]], requires_grad=True)
    student = torch.tensor([[1.0, 2.0, -70.0]], requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    kl = distill(teacher, student, valid, 0.5, 1.0)
    p = torch.tensor([4.0, 0.0]).softmax(0)
    expected = (p * (p.log() - torch.tensor([1.0, 2.0]).log_softmax(0))).sum()
    torch.testing.assert_close(kl, expected)
    kl.backward()
    assert teacher.grad is None and student.grad[0, 0] < 0 and student.grad[0, 2] == 0
    assert distill(teacher, student, torch.tensor([[True, False, False]]), 0.5, 0.1) == 0


def test_directional_evidence_scale_invariance_and_clipping(cfg):
    state = Evidence(replace(cfg, decay=0.5), 2)
    for task in range(2):
        state.observe(0, task, torch.ones(2))
    state.observe(0, 0, torch.ones(2) * 100)
    state.observe(0, 1, -torch.ones(2))
    weights = state.weights(torch.tensor([0]), torch.tensor([[True, True]]))
    assert weights[0, 0] > weights[0, 1]
    assert weights.max() <= 1.2 and weights.min() >= 0.8
    assert not state.seen[1:].any() and not weights.requires_grad
    torch.testing.assert_close(state.first[0, 0], torch.full((2,), 1 / math.sqrt(2)))
    assert state.first[0, 1].count_nonzero() == 0


def test_joint_backward_and_probe_interval(model, batch, cfg):
    evidence = Evidence(cfg, cfg.width**2)
    result = objective(model, batch, evidence, step=1)
    assert all(p.grad is None for p in model.parameters())
    assert evidence.seen.any()
    before = evidence.first.clone()
    result["total"].backward()
    for p in (
        model.predictor.weight,
        model.gate.weight,
        model.blocks[-1].out.weight,
        model.blocks[0].moe.router.weight,
        model.item_out.weight,
    ):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    objective(model, batch, evidence, step=2)
    torch.testing.assert_close(evidence.first, before)


def test_empty_retrieval_supervision_retains_ranking(model, batch, cfg):
    batch["labels"][..., 0] = 0
    batch["labels"][..., 1] = -1
    batch["negatives"].zero_()
    state = Evidence(cfg, cfg.width**2)
    out = objective(model, batch, state, 1)
    assert not out["active"][:, 0].any() and out["active"][:, 1].all()
    assert not state.seen[:, 0].any()
    out["total"].backward()
    assert torch.isfinite(model.predictor.weight.grad).all()
