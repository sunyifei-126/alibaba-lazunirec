# LazUnirec · Joint retrieval and ranking

[中文](README.zh-CN.md) · [Method](docs/method.md) · [Data](docs/data.md) · [Experiments](docs/experiments.md)

This PyTorch project retrieves items and scores click and conversion probabilities from one user history. It implements [LazUnirec: Unifying Retrieval and Ranking in Multi-scenario Industrial Recommendation](https://arxiv.org/abs/2611.32590) by Xiaodong Li et al.

[Validation](docs/validation.md) · [PyTorch API example](examples/compare_cache.py)

## What's included

- A single request encoder for chronological events and an optional trigger item.
- Multiple retrieval interests, chunked full-catalog search, and candidate-level CTR and conditional CVR scores.
- Separate low-rank Q/K/V adapters and task-private SwiGLU experts alongside a shared top-k expert pool.
- Gradient-direction reliability estimates by scenario and task, plus listwise distillation from ranking to retrieval.
- A CPU runner, synthetic request generator, JSONL input, evaluation, checkpoints and a cache equivalence example.

## Run the full pipeline

Start with Python 3.11 or newer. The demo uses a local catalog and needs no data download.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
lazunirec demo --output outputs/demo
```

The demo generates 64 items and 96 requests across three scenarios. It trains on the first 72 requests, reloads the checkpoint, evaluates the last 24 and scores three unlabeled queries. Open these files in `outputs/demo`.

| File | Contents |
| --- | --- |
| `queries.jsonl` | Request snapshots with history, profile and candidate IDs |
| `predictions.jsonl` | Scores for the supplied candidates in input order |
| `recommendations.jsonl` | Top ten by retrieval, then reordered by predicted CTR |
| `metrics.json` | Training objective, catalog hit rate and ranking AUC/GAUC |
| `model.pt` | Model, configuration, catalog, training cutoff and gradient statistics |

One candidate from the recorded demo, rounded to four decimals, looks like this.

```json
{"item":"sku-37","retrieval":1.1150,"ctr":0.2910,"cvr":0.4408,"ctcvr":0.1283}
```

The retrieval score is unbounded. Each candidate has a click probability and a probability of conversion given a click. Their product estimates the probability of clicking and converting. Synthetic data makes the pipeline reproducible but does not establish production accuracy.

## How the request is shared

```text
history: H1 → H2 → H3 → trigger or placeholder
             layer-wise shared keys and values
                    ├── R1  R2  ...  RK   → catalog scores → shortlist
                    └── T1  T2  ...  TN   → click and conversion logits
```

Every R or T token reads the valid prefix and its own key. No candidate reads another candidate or a retrieval query. As a result the same cache can score a list or its members separately. Compare those two paths with the saved model.

```bash
python examples/compare_cache.py outputs/demo/model.pt outputs/demo/queries.jsonl
```

## Use individual commands

```bash
lazunirec generate --output outputs/data
lazunirec train --catalog outputs/data/catalog.jsonl --data outputs/data/train.jsonl --output outputs/model.pt --epochs 2
lazunirec evaluate --checkpoint outputs/model.pt --data outputs/data/test.jsonl --k 10
lazunirec predict --checkpoint outputs/model.pt --data outputs/data/queries.jsonl --output outputs/scores.jsonl
lazunirec recommend --checkpoint outputs/model.pt --data outputs/data/queries.jsonl --k 10 --chunk 32 --output outputs/top10.jsonl
```

Use `predict` for a logged candidate list. Use `recommend` to search the checkpoint's catalog. The latter ignores supplied candidate IDs for selection and accepts requests without a candidate field. The [data guide](docs/data.md) provides an editable request and describes timestamp, missing-label and ID rules.

## Source map

| File | Main operation |
| --- | --- |
| [data.py](src/lazunirec/data.py) | Snapshot validation, feature lookup, padding and uniform negative sampling |
| [layers.py](src/lazunirec/layers.py) | Structured attention, private adapters, sparse routing and experts |
| [model.py](src/lazunirec/model.py) | Prefix cache, interest gate, retrieval and ranking |
| [losses.py](src/lazunirec/losses.py) | Sampled softmax, masked binary losses, directional evidence, KL and router penalty |
| [pipeline.py](src/lazunirec/pipeline.py) | Optimization, serialization, exact search and inference |
| [metrics.py](src/lazunirec/metrics.py) | Tie-aware AUC and user-weighted GAUC |

The [method guide](docs/method.md) maps equations 1–18 to these operations. [paper.json](examples/paper.json) supplies the reported backbone, routing and distillation settings. The compact defaults shorten the warmup and reduce model size for local runs. See [experiments](docs/experiments.md) for ablations and the distinction between request-level hit rate and ranking quality.

The source study used industrial request logs. This project uses a fixed catalog, numeric side features, synthetic feedback and exact search. It implements in-request cache reuse and runs in CPU float32. Cross-request cache management, custom accelerator kernels, low-precision deployment and production experiments are outside the tested scope.

```bash
ruff check src tests examples
python -m pytest -q
python -m build
```

Code is available under the [MIT license](LICENSE). See [CITATION.cff](CITATION.cff) for the paper reference.
