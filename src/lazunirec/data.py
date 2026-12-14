"""Snapshot requests and a catalog available before the training window."""

import json
import math
import random
from pathlib import Path

import torch


def read_rows(path):
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"expected object at line {line_no}")
                yield row


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")


def key(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("IDs must be nonempty strings")
    return value


def integer(value, upper=None):
    if type(value) is not int or value < 0 or (upper is not None and value >= upper):
        raise ValueError(f"invalid integer or category {value!r}")
    return value


def vector(values, size):
    if (
        not isinstance(values, list)
        or not values
        or len(values) != size
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
    ):
        raise ValueError(f"expected {size} finite features")
    return values


class Catalog:
    def __init__(self, records):
        self.records = list(records)
        if not self.records:
            raise ValueError("empty catalog")
        self.ids = [key(row["item"]) for row in self.records]
        self.mapping = {item: i + 1 for i, item in enumerate(self.ids)}
        if len(self.mapping) != len(self.ids):
            raise ValueError("duplicate catalog ID")
        width = len(self.records[0]["side"])
        self.side = torch.tensor(
            [vector(row["side"], width) for row in self.records], dtype=torch.float32
        )
        if not torch.isfinite(self.side).all():
            raise ValueError("side features exceed float32 range")

    def index(self, item):
        if key(item) not in self.mapping:
            raise ValueError(f"unknown item {item!r}")
        return self.mapping[item]


def parse(row, catalog, cfg, *, labeled=False, need_candidates=True):
    rid, user = key(row["request"]), key(row["user"])
    time = integer(row["time"])
    scenario = integer(row["scenario"], cfg.scenarios)
    profile = vector(row["profile"], cfg.profile_dim)
    trigger = 0 if row.get("trigger") is None else catalog.index(row["trigger"])
    if not isinstance(row["history"], list):
        raise ValueError("history must be a list")
    last = -1
    history = []
    for event in row["history"]:
        t = integer(event["time"])
        if not last <= t < time or not t <= integer(event.get("available", t)) < time:
            raise ValueError("history must be chronological and available strictly before scoring")
        history.append((catalog.index(event["item"]), integer(event["scenario"], cfg.scenarios)))
        last = t
    seen, candidates = set(), []
    raw = row.get("candidates", [])
    if not isinstance(raw, list) or (need_candidates and not raw):
        raise ValueError("provide a nonempty candidate list")
    for candidate in raw:
        item = catalog.index(candidate["item"])
        if item in seen:
            raise ValueError("duplicate candidate within a request")
        seen.add(item)
        click, conversion = candidate.get("click"), candidate.get("conversion")
        if click is not None:
            integer(click, 2)
        if conversion is not None:
            integer(conversion, 2)
            if click != 1:
                raise ValueError("conversion labels require an observed click")
        candidates.append((item, click, conversion))
    labels_at = row.get("labels_at")
    if labeled and (integer(labels_at) < time or not any(c is not None for _, c, _ in candidates)):
        raise ValueError("labeled requests require observed clicks and a valid labels_at")
    return dict(
        request=rid,
        user=user,
        time=time,
        labels_at=labels_at,
        scenario=scenario,
        profile=profile,
        trigger=trigger,
        history=history[-cfg.max_history :],
        candidates=candidates,
    )


def requests(path, catalog, cfg, **kwargs):
    rows, seen = [], set()
    for raw in read_rows(path):
        row = parse(raw, catalog, cfg, **kwargs)
        if row["request"] in seen:
            raise ValueError("duplicate request ID")
        seen.add(row["request"])
        rows.append(row)
    if not rows:
        raise ValueError("empty request file")
    return rows


def sample_negatives(row, size, count, rng):
    # Unobserved exposures are not automatically labeled as negative.
    excluded = {i for i, _ in row["history"]}
    excluded.update(i for i, click, _ in row["candidates"] if click != 0)
    if row["trigger"]:
        excluded.add(row["trigger"])
    n = min(count, size - len(excluded))
    if n <= 0:
        return []
    if n * 4 >= size or len(excluded) * 2 >= size:
        return rng.sample([i for i in range(1, size + 1) if i not in excluded], n)
    result = set()
    while len(result) < n:
        item = rng.randint(1, size)
        if item not in excluded:
            result.add(item)
    return sorted(result)


def collate(rows, catalog, cfg, rng=None):
    b = len(rows)
    h = max(1, max(len(r["history"]) for r in rows))
    c = max(1, max(len(r["candidates"]) for r in rows))
    batch = {
        k: torch.tensor([r[k] for r in rows], dtype=torch.long) for k in ("scenario", "trigger")
    }
    batch.update(
        profile=torch.tensor([r["profile"] for r in rows], dtype=torch.float32),
        history=torch.zeros(b, h, dtype=torch.long),
        history_scenario=torch.zeros(b, h, dtype=torch.long),
        candidates=torch.zeros(b, c, dtype=torch.long),
        labels=torch.full((b, c, 2), -1.0),
        negatives=torch.zeros(b, cfg.negatives, dtype=torch.long),
    )
    if not torch.isfinite(batch["profile"]).all():
        raise ValueError("nonfinite profile")
    for index, row in enumerate(rows):
        for j, (item, scenario) in enumerate(row["history"]):
            batch["history"][index, j] = item
            batch["history_scenario"][index, j] = scenario
        for j, (item, click, conversion) in enumerate(row["candidates"]):
            batch["candidates"][index, j] = item
            for k, label in enumerate((click, conversion)):
                if label is not None:
                    batch["labels"][index, j, k] = label
        if rng is not None:
            negs = sample_negatives(row, len(catalog.ids), cfg.negatives, rng)
            batch["negatives"][index, : len(negs)] = torch.tensor(negs, dtype=torch.long)
    return batch


def generate(directory, seed=11):
    """Artificial snapshots with three scenarios and chronological feedback."""
    rng = random.Random(seed)
    root = Path(directory)
    catalog = [
        {"item": f"sku-{i:02}", "side": [float(i % 4 == j) for j in range(4)]} for i in range(64)
    ]
    write_rows(root / "catalog.jsonl", catalog)
    histories = [[] for _ in range(8)]
    rows = []
    for index in range(96):
        user, scenario = index % 8, index % 3
        t = 1000 + 10 * index
        profile = [float(user % 4 == j) for j in range(4)]
        current = []
        for item in rng.sample(catalog, rng.randint(3, 7)):
            affinity = item["side"][user % 4]
            clicked = int(rng.random() < 0.12 + 0.55 * affinity)
            converted = int(rng.random() < 0.22 + 0.24 * affinity) if clicked else None
            current.append(dict(item=item["item"], click=clicked, conversion=converted))
        rows.append(
            dict(
                request=f"req-{index:03}",
                user=f"u-{user}",
                time=t,
                labels_at=t + 3,
                scenario=scenario,
                trigger=rng.choice(catalog)["item"] if scenario else None,
                profile=profile,
                history=list(histories[user]),
                candidates=current,
            )
        )
        for item in current:
            if item["click"]:
                histories[user].append(
                    dict(item=item["item"], time=t, available=t + 3, scenario=scenario)
                )
    write_rows(root / "train.jsonl", rows[:72])
    write_rows(root / "test.jsonl", rows[72:])
    queries = []
    for row in rows[72:75]:
        clean = {k: v for k, v in row.items() if k not in ("candidates", "labels_at")}
        clean["candidates"] = [{"item": c["item"]} for c in row["candidates"]]
        queries.append(clean)
    write_rows(root / "queries.jsonl", queries)
    return {"items": len(catalog), "train": 72, "test": 24, "queries": len(queries)}
