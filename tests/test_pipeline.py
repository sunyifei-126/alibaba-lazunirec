import json
import os
import subprocess
import sys

import pytest
import torch

from lazunirec.data import generate, read_rows, write_rows
from lazunirec.pipeline import evaluate, load, predict, train


def test_checkpoint_and_unlabeled_serving(tmp_path, cfg):
    generate(tmp_path)
    ckpt = tmp_path / "model.pt"
    train(tmp_path / "train.jsonl", tmp_path / "catalog.jsonl", ckpt, cfg=cfg, epochs=1)
    model, catalog, state = load(ckpt)
    assert not model.training and cfg == model.cfg and state["evidence"]["seen"].any()
    torch.testing.assert_close(model.side[1:], catalog.side)
    with pytest.raises(ValueError, match="strictly after"):
        evaluate(ckpt, tmp_path / "train.jsonl")
    dest = tmp_path / "scores.jsonl"
    queries = list(read_rows(tmp_path / "queries.jsonl"))
    predict(ckpt, tmp_path / "queries.jsonl", dest)
    first = list(read_rows(dest))
    for q, row in zip(queries, first, strict=True):
        assert [i["item"] for i in q["candidates"]] == [i["item"] for i in row["results"]]
        for r in row["results"]:
            assert 0 <= r["ctcvr"] <= r["ctr"] <= 1
            assert r["ctcvr"] == pytest.approx(r["ctr"] * r["cvr"])
    for q in queries:
        q.pop("candidates")
    write_rows(tmp_path / "no_items.jsonl", queries)
    predict(ckpt, tmp_path / "no_items.jsonl", dest, retrieve_k=7, chunk=3)
    for row in read_rows(dest):
        assert len({r["item"] for r in row["results"]}) == 7
        scores = [r["ctr"] for r in row["results"]]
        assert scores == sorted(scores, reverse=True)


def test_cli_from_outside_checkout(tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    cmd = [sys.executable, "-m", "lazunirec.cli", "demo", "--output", "demo", "--epochs", "1"]
    run = subprocess.run(
        cmd, cwd=tmp_path, env=env, text=True, capture_output=True, check=True, timeout=90
    )
    result = json.loads(run.stdout)
    assert result["recommendations"]["predictions"] == 30
    assert result["evaluation"]["eligible_requests"] > 0
    assert (tmp_path / "demo/model.pt").is_file()
