"""Fit once, evaluate logged requests, or retrieve and rerank the catalog."""

import json
import random
from dataclasses import asdict
from pathlib import Path

import torch

from .config import Config
from .data import Catalog, collate, generate, read_rows, requests, write_rows
from .losses import Evidence, objective
from .metrics import binary_report
from .model import LazUnirec, match


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def train(data, catalog, output, *, cfg=None, epochs=2, seed=11):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    cfg = cfg or Config()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    items = Catalog(read_rows(catalog))
    rows = requests(data, items, cfg, labeled=True)
    model = LazUnirec(items.side, cfg)
    state = Evidence(cfg, cfg.width**2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    totals, step, active = [], 0, [0, 0]
    for _ in range(epochs):
        rng.shuffle(rows)
        running = 0.0
        for group in chunks(rows, cfg.batch_size):
            step += 1
            batch = collate(group, items, cfg, rng)
            optimizer.zero_grad(set_to_none=True)
            result = objective(model, batch, state, step)
            loss = result["total"]
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            running += loss.item() * len(group)
            active = [a + n for a, n in zip(active, result["active"].sum(0).tolist())]
        totals.append(running / len(rows))
    until = max(r["labels_at"] for r in rows)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": 1,
            "config": asdict(cfg),
            "model": model.state_dict(),
            "items": items.ids,
            "evidence": state.state_dict(),
            "steps": step,
            "seed": seed,
            "trained_until": until,
        },
        output,
    )
    return {
        "requests": len(rows),
        "epochs": epochs,
        "steps": step,
        "epoch_objective": totals,
        "retrieval_observations": active[0],
        "ranking_observations": active[1],
        "trained_until": until,
    }


def load(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format") != 1:
        raise ValueError("unsupported checkpoint format")
    cfg = Config(**state["config"])
    side = state["model"]["side"][1:]
    catalog = Catalog(
        [
            {"item": item, "side": features}
            for item, features in zip(state["items"], side.tolist(), strict=True)
        ]
    )
    model = LazUnirec(catalog.side, cfg)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, catalog, state


def later_requests(path, catalog, state, cfg, **kwargs):
    rows = requests(path, catalog, cfg, **kwargs)
    if any(row["time"] <= state["trained_until"] for row in rows):
        raise ValueError("score only requests strictly after training label availability")
    return rows


@torch.no_grad()
def evaluate(checkpoint, data, *, k=10):
    model, catalog, state = load(checkpoint)
    rows = later_requests(data, catalog, state, model.cfg, labeled=True)
    observations = [[], []]
    hits = []
    for group in chunks(rows, model.cfg.batch_size):
        batch = collate(group, catalog, model.cfg)
        ctx = model.encode(batch)
        interests, _ = model.retrieve(ctx)
        _, top = model.search(interests, k)
        logits, _ = model.rank(ctx, batch["candidates"])
        for row, ids, pred in zip(group, top.tolist(), logits.tolist()):
            clicked = {item for item, click, _ in row["candidates"] if click == 1}
            if clicked:
                hits.append(int(bool(clicked.intersection(ids))))
            for (_, click, conversion), scores in zip(row["candidates"], pred):
                for task, label in enumerate([click, conversion]):
                    if label is not None:
                        observations[task].append((row["user"], scores[task], label))
    return {
        "k": k,
        "eligible_requests": len(hits),
        "hit_rate": sum(hits) / len(hits) if hits else None,
        "ctr": binary_report(observations[0]),
        "cvr": binary_report(observations[1]),
    }


@torch.no_grad()
def predict(checkpoint, data, output, *, retrieve_k=None, chunk=512):
    model, catalog, state = load(checkpoint)
    rows = later_requests(data, catalog, state, model.cfg, need_candidates=retrieve_k is None)
    predictions = []
    for group in chunks(rows, model.cfg.batch_size):
        batch = collate(group, catalog, model.cfg)
        ctx = model.encode(batch)
        interests, _ = model.retrieve(ctx)
        if retrieve_k is None:
            ids = batch["candidates"]
            scores = match(interests, model.item_vectors(ids))
        else:
            scores, ids = model.search(interests, retrieve_k, chunk)
        logits, _ = model.rank(ctx, ids)
        for row, items, raw, probs in zip(
            group, ids.tolist(), scores.tolist(), logits.sigmoid().tolist()
        ):
            results = []
            for item, score, (ctr, cvr) in zip(items, raw, probs):
                if item:
                    results.append(
                        {
                            "item": catalog.ids[item - 1],
                            "retrieval": score,
                            "ctr": ctr,
                            "cvr": cvr,
                            "ctcvr": ctr * cvr,
                        }
                    )
            if retrieve_k is not None:
                results.sort(key=lambda item: -item["ctr"])
            predictions.append({"request": row["request"], "results": results})
    write_rows(output, predictions)
    return {
        "requests": len(predictions),
        "predictions": sum(len(r["results"]) for r in predictions),
    }


def demo(output, *, seed=11, epochs=2):
    root = Path(output)
    report = {"data": generate(root, seed)}
    ckpt = root / "model.pt"
    report["training"] = train(
        root / "train.jsonl", root / "catalog.jsonl", ckpt, seed=seed, epochs=epochs
    )
    report["evaluation"] = evaluate(ckpt, root / "test.jsonl")
    report["scoring"] = predict(ckpt, root / "queries.jsonl", root / "predictions.jsonl")
    report["recommendations"] = predict(
        ckpt, root / "queries.jsonl", root / "recommendations.jsonl", retrieve_k=10
    )
    (root / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
