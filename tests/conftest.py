import random

import pytest
import torch

from lazunirec import Config, LazUnirec
from lazunirec.data import Catalog, collate, generate, read_rows, requests


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(1)
    torch.manual_seed(41)


@pytest.fixture
def cfg():
    return Config(width=16, heads=2, layers=2, hidden=24, interests=3, negatives=5)


@pytest.fixture
def sample(tmp_path, cfg):
    generate(tmp_path)
    catalog = Catalog(read_rows(tmp_path / "catalog.jsonl"))
    rows = requests(tmp_path / "train.jsonl", catalog, cfg, labeled=True)
    return catalog, [rows[i] for i in (0, 9, 19, 35, 47)]


@pytest.fixture
def batch(sample, cfg):
    return collate(sample[1], sample[0], cfg, random.Random(3))


@pytest.fixture
def model(sample, cfg):
    return LazUnirec(sample[0].side, cfg).eval()
