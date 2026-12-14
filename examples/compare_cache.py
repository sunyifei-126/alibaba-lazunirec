"""Compare one prefix shared across candidates with separate model calls."""

import argparse

import torch

from lazunirec.data import collate, requests
from lazunirec.pipeline import load

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("queries")
args = parser.parse_args()
torch.set_num_threads(1)
model, catalog, _ = load(args.checkpoint)
row = requests(args.queries, catalog, model.cfg)[0]
batch = collate([row], catalog, model.cfg)
with torch.no_grad():
    cache = model.encode(batch)
    interests, _ = model.retrieve(cache)
    scores, retrieved = model.search(interests, 5)
    jointly, _ = model.rank(cache, retrieved)
    separately = torch.cat(
        [model.rank(model.encode(batch), item)[0] for item in retrieved.split(1, dim=1)], dim=1
    )
    torch.testing.assert_close(jointly, separately, atol=1e-5, rtol=1e-5)
    print("Max absolute logit difference", (jointly - separately).abs().max().item())
    for item, score, probs in zip(retrieved[0], scores[0], jointly[0].sigmoid()):
        print(catalog.ids[item.item() - 1], round(score.item(), 4), probs.tolist())
