"""Per-request task objectives, directional evidence and listwise distillation."""

import torch
from torch import nn
from torch.nn import functional as F


def sampled_loss(scores, negative_scores, positives, negative_valid):
    """Eq. 1. Every positive competes only with sampled negatives."""
    eligible = positives.any(1) & negative_valid.any(1)
    # A finite sentinel keeps all-missing rows safe in backward.
    floor = torch.finfo(scores.dtype).min
    log_neg = negative_scores.masked_fill(~negative_valid, floor).logsumexp(1)
    losses = F.softplus(log_neg[:, None] - scores).masked_fill(~positives, 0)
    return losses.sum(1) / positives.sum(1).clamp_min(1), eligible


def ranking_loss(logits, labels, valid):
    observed = labels.ge(0) & valid[..., None]
    observed[..., 1] &= labels[..., 0].eq(1)
    terms = F.binary_cross_entropy_with_logits(logits, labels.clamp_min(0), reduction="none")
    by_task = terms.masked_fill(~observed, 0).sum(1) / observed.sum(1).clamp_min(1)
    return by_task.sum(1), observed.any((1, 2))


def distill(teacher, student, valid, teacher_temp, student_temp):
    """KL(teacher || student), restricted to candidates in this request."""
    if not valid.any(1).all():
        raise ValueError("distillation requires a candidate in every row")

    def log_probs(x, temp):
        logits = (x / temp).masked_fill(~valid, -torch.inf)
        return F.log_softmax(logits, 1).masked_fill(~valid, 0)

    p = log_probs(teacher.detach(), teacher_temp)
    q = log_probs(student, student_temp)
    return (p.exp() * (p - q)).sum(1).mean()


class Evidence(nn.Module):
    """Probe one shared projection and maintain per-scenario, per-task moments."""

    def __init__(self, cfg, probe_size):
        super().__init__()
        self.cfg = cfg
        dims = (cfg.scenarios, 2, probe_size)
        self.register_buffer("first", torch.zeros(dims))
        self.register_buffer("second", torch.zeros(dims))
        self.register_buffer("seen", torch.zeros(dims[:2], dtype=torch.bool))

    @torch.no_grad()
    def observe(self, scenario, task, grad):
        vector = grad.detach().flatten().float()
        if not torch.isfinite(vector).all():
            raise FloatingPointError("nonfinite gradient probe")
        if vector.norm() == 0:
            return
        direction = F.normalize(vector, dim=0)
        weight = 1 - self.cfg.decay if self.seen[scenario, task] else 1.0
        self.first[scenario, task].lerp_(direction, weight)
        self.second[scenario, task].lerp_(direction.square(), weight)
        self.seen[scenario, task] = True

    @torch.no_grad()
    def weights(self, scenarios, active):
        if not self.cfg.probe_every:
            return torch.ones_like(active, dtype=torch.float32)
        variance = (self.second - self.first.square()).clamp_min(0)
        evidence = (variance + 1e-8).rsqrt().clamp_max(self.cfg.evidence_cap)
        reliability = 1 - 1 / (1 + evidence.mean(-1))
        values = reliability[scenarios]
        if not active.any():
            return torch.ones_like(values)
        mean = values[active].mean().clamp_min(1e-8)
        return (values / mean).clamp(0.8, 1.2)

    def combine(self, losses, active, scenarios, probe, step):
        interval = self.cfg.probe_every
        if interval and (step - 1) % interval == 0:
            for scenario in scenarios.unique().tolist():
                for task in range(2):
                    rows = (scenarios == scenario) & active[:, task]
                    if rows.any():
                        grad = torch.autograd.grad(
                            losses[rows, task].mean(), probe, retain_graph=True
                        )[0]
                        self.observe(scenario, task, grad)
        weights = self.weights(scenarios, active)
        return ((weights * losses * active).sum(0) / active.sum(0).clamp_min(1)).sum(), weights


def objective(model, batch, evidence, step):
    if step < 1:
        raise ValueError("step starts at one")
    out = model(batch)
    cfg = model.cfg
    valid = batch["candidates"].ne(0)
    positives = valid & batch["labels"][..., 0].eq(1)
    ret, ret_active = sampled_loss(
        out["scores"], out["negative_scores"], positives, batch["negatives"].ne(0)
    )
    rank, rank_active = ranking_loss(out["logits"], batch["labels"], valid)
    losses = torch.stack([ret, rank], 1)
    active = torch.stack([ret_active, rank_active], 1)
    weighted, weights = evidence.combine(
        losses, active, batch["scenario"], model.blocks[-1].out.weight, step
    )
    kd = distill(out["logits"][..., 0], out["scores"], valid, cfg.teacher_temp, cfg.student_temp)
    factor = cfg.kd_max * min(1, step / max(1, cfg.kd_warmup))
    total = weighted + factor * kd + cfg.z_weight * out["z"]
    return {
        "total": total,
        "weighted": weighted,
        "kd": kd,
        "z": out["z"],
        "weights": weights,
        "active": active,
    }
