# Executed validation

Local checks on 2026-12-14 used macOS arm64, Python 3.12.13, PyTorch 2.15.0, pytest 9.2.0 and Ruff 0.17.7. All neural computation was on CPU.

| Check | Observed result |
| --- | --- |
| `ruff check src tests examples` | Passed |
| `python -m pytest -q` | 32 tests passed |
| Compact demo, seed 11 | 72 training requests, two epochs, 18 updates, 24 later evaluation requests |
| Checkpoint-based inference | Three queries, 13 logged candidate scores and 30 reranked catalog items |
| Cached versus separate scoring | Maximum absolute logit difference of 2.98 × 10⁻⁷ over five retrieved candidates |
| Distillation disabled | Completed one epoch plus held-out evaluation |
| `python -m build --no-isolation` | Built source archive and wheel |
| Wheel installation | Imported from a separate environment outside the checkout and ran a one-epoch CLI demo |

The model tests check the structured attention kernel against a dense mask in both forward and backward passes, prefix causality, candidate permutation and isolation, router outputs against dense expert evaluation, and task-private gradient ownership. Other tests cover sampled denominators, conditional labels, teacher detachment, zero-positive requests, probe cadence, cache reuse, negative sampling, ties, checkpoint integrity and inference.

## Larger forward pass

A separate inference run used [paper.json](../examples/paper.json), the synthetic 64-item catalog, two CPU threads and a constructed sequence of 2,048 events. A batch of one request with 15 candidate IDs returned finite retrieval scores, eight 256-dimensional interests and a `[1,15,2]` ranking tensor. This check covers a forward pass only. The small configuration was used for training.

## Metric interpretation

In the compact two-epoch run, 17 test requests contained at least one click. Exact search hit a clicked item in two of them at K=10. The ranker evaluated 124 click labels and 31 conditional conversion labels. Reported AUC values were 0.5193 and 0.4958 respectively. These measurements verify execution on artificial inputs. No industrial accuracy, online lift or serving latency was measured.
