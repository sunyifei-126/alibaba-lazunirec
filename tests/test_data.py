import random
from dataclasses import replace

import pytest

from lazunirec.data import Catalog, parse, read_rows, sample_negatives
from lazunirec.metrics import auc, binary_report


def test_no_negative_overlap(sample):
    catalog, rows = sample
    for row in rows:
        draws = sample_negatives(row, len(catalog.ids), 100, random.Random(3))
        banned = {row["trigger"], *(i for i, _ in row["history"])}
        banned.update(i for i, click, _ in row["candidates"] if click != 0)
        assert set(draws).isdisjoint(banned)
        assert len(draws) == len(set(draws)) and min(draws) > 0


def test_recent_history_and_delayed_events(cfg, sample, tmp_path):
    catalog, _ = sample
    row = list(read_rows(tmp_path / "train.jsonl"))[-1]
    row["history"] = [{"item": "sku-0" + str(i), "scenario": 1, "time": i} for i in range(4)]
    assert parse(row, catalog, replace(cfg, max_history=2))["history"] == [(3, 1), (4, 1)]
    row["history"][-1]["available"] = row["time"]
    with pytest.raises(ValueError, match="strictly before"):
        parse(row, catalog, cfg)
    row["history"][-1]["time"] = row["time"]
    with pytest.raises(ValueError):
        parse(row, catalog, cfg)


@pytest.mark.parametrize(
    "bad", ["dup", "invalid_cvr", "unknown", "profile", "scenario", "labels_at"]
)
def test_bad_request_rejected(cfg, sample, tmp_path, bad):
    catalog, _ = sample
    row = next(read_rows(tmp_path / "train.jsonl"))
    if bad == "dup":
        row["candidates"].append(row["candidates"][0])
    elif bad == "invalid_cvr":
        row["candidates"][0].update(click=0, conversion=1)
    elif bad == "unknown":
        row["trigger"] = "absent"
    elif bad == "profile":
        row["profile"][0] = float("inf")
    elif bad == "scenario":
        row["scenario"] = cfg.scenarios
    else:
        row["labels_at"] = row["time"] - 1
    with pytest.raises(ValueError):
        parse(row, catalog, cfg, labeled=True)


def test_catalog_rejects_duplicates():
    with pytest.raises(ValueError):
        Catalog([{"item": "i", "side": [1]}] * 2)


def test_auc_ties_and_gauc_weighting():
    assert auc([(0.5, 1), (0.5, 0)]) == 0.5
    assert auc([(0.1, 1)]) is None and auc([]) is None
    rows = [
        ("a", 1.0, 1),
        ("a", 0.0, 0),
        ("b", 0.0, 1),
        ("b", 1.0, 0),
        ("b", 1.0, 0),
        ("c", 1.0, 1),
    ]
    report = binary_report(rows)
    assert report["eligible_users"] == 2 and report["gauc"] == pytest.approx(2 / 5)
