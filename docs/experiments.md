# Running comparisons

Keep the catalog, request files, initialization seed, number of epochs and evaluation K fixed. Generate data once. Use the same train/test windows across runs. For real tuning, reserve an additional validation window after all training labels mature and keep the final test data separate.

```bash
lazunirec generate --output outputs/data --seed 11
lazunirec train --data outputs/data/train.jsonl --catalog outputs/data/catalog.jsonl --output outputs/full.pt --seed 11 --epochs 2
lazunirec train --data outputs/data/train.jsonl --catalog outputs/data/catalog.jsonl --output outputs/no-kd.pt --config examples/no_distillation.json --seed 11 --epochs 2
lazunirec evaluate --checkpoint outputs/full.pt --data outputs/data/test.jsonl --k 10
lazunirec evaluate --checkpoint outputs/no-kd.pt --data outputs/data/test.jsonl --k 10
```

Each JSON configuration overrides fields in [Config](../src/lazunirec/config.py). Change one component at a time and retrain. When changing network dimensions, the same random seed does not guarantee identical initial weights across architectures.

| Comparison | Override |
| --- | --- |
| No task-specific low-rank updates | `{"retrieval_rank":0,"ranking_rank":0}` |
| Shared experts only | `{"private_experts":false}` |
| Equal task weights | `{"probe_every":0}` |
| No ranking-to-retrieval transfer | `{"kd_max":0}` |
| One retrieval interest | `{"interests":1}` |

For multiple cutoffs repeat `evaluate` with different K. For each task, report both AUC and GAUC along with their sample counts. A model can reorder candidates within users differently from its global ordering. Catalog HR measures a separate decision before candidate ranking.

## Configurations

| Setting | Compact | Paper backbone |
| --- | ---: | ---: |
| Layers / width / heads | 2 / 32 / 4 | 5 / 256 / 4 |
| History limit / retrieval queries | 64 / 4 | 2048 / 8 |
| Retrieval / ranking adapter ranks | 4 / 8 | 8 / 16 |
| Shared experts / selected | 4 / 2 | 14 / 2 |
| Expert intermediate width | 64 | 1024 |
| Probe interval / EMA decay | 2 / 0.99 | 100 / 0.99 |
| Teacher / student temperatures | 0.5 / 0.1 | 0.5 / 0.01 |
| KD maximum / warmup steps | 0.05 / 10 | 0.05 / 5000 |

Use `--config examples/paper.json --epochs 1` for the larger configuration. The article reports up to 15 candidates, a 25-day training window and the next day for testing. Input data determines these quantities. Both configurations use router regularization 0.001. The local defaults for side features, optimizer learning rate, negative pool, probe matrix, evidence cap, conditional CVR and exact catalog search are engineering choices. Checkpoints support inference and retain moment diagnostics. They do not contain optimizer state for exact training resumption.

The artificial data is designed to exercise mixed scenarios, variable candidate counts, delayed labels and cold starts. The corresponding results cannot estimate real business performance.
