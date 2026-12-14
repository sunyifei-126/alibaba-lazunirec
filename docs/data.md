# Request and catalog contract

Each file is UTF-8 JSONL with one object per line. Numeric features should be transformed with training-only statistics. Use integer times in one consistent unit. A fixed catalog snapshot must be available before any training request.

## Catalog

```json
{"item":"a","side":[1,0]}
{"item":"b","side":[0,1]}
{"item":"c","side":[0.5,0.5]}
```

Items are unique nonempty strings. Each side vector has the same positive width and finite values. Row order defines IDs 1 through N. Zero is reserved for padding and the absence of a trigger. The checkpoint stores this order and the feature table. Unknown IDs fail validation so an incompatible snapshot cannot silently change the item mapping.

## Labeled request

```json
{"request":"r1","user":"u1","time":100,"labels_at":104,"scenario":1,"profile":[1,0,0,0],"trigger":"a","history":[{"item":"a","scenario":0,"time":71,"available":75}],"candidates":[{"item":"b","click":1,"conversion":0},{"item":"c","click":0,"conversion":null}]}
```

- `request` is unique within a file. `user` groups evaluation observations for GAUC. Neither string is embedded.
- `scenario` is an integer in `[0, scenarios)`. A null or omitted `trigger` selects a learned placeholder. The generator uses scenario 0 without a trigger, and 1 and 2 with triggers.
- `profile` contains `profile_dim` finite values. A history event records its own scenario. Histories run oldest to newest, with input order preserved for ties. Both event time and `available` must be strictly earlier than request time. Availability defaults to event time. Truncation retains the latest `max_history` events.
- Each candidate occurs once per request. Click and conversion labels may be 0, 1, omitted or null. The project models conversion conditional on an observed click. Omit conversion on unclicked items. For delayed conversions, omit immature labels instead of treating them as negatives.
- A training or evaluation row needs at least one observed click label, including a 0, and a `labels_at` timestamp at or after scoring. Set it to the latest availability of the included labels. Evaluation and prediction require times strictly after the maximum training `labels_at`.
- Data is split externally. Keep whole requests together and include only historical information available at scoring. All candidates in a row share its timestamp. Training never groups unrelated requests by clock time alone.

## Serving request

```json
{"request":"r2","user":"u1","time":150,"scenario":0,"profile":[1,0,0,0],"trigger":null,"history":[{"item":"b","scenario":1,"time":100,"available":104}],"candidates":[{"item":"c"},{"item":"a"}]}
```

`predict` needs at least one candidate. For `recommend`, omit `candidates` to retrieve directly from the full checkpoint catalog. The latter can return previously seen items. Neither command consumes current labels as features.

## Sampling and evaluation

Training uses observed clicks as positives. Each request gets a uniform sample without replacement from the catalog after excluding retained history, the trigger, positives and candidates with unknown click labels. Observed non-clicks and other catalog items are eligible. An unexposed item is a sampled contrast, not a supervised CTR negative. The same sampled set is shared by all positives in the row. When the pool is small the sampler returns all eligible IDs. A row without positives or eligible negatives contributes no sampled retrieval loss. Other task losses remain available.

Evaluation measures retrieval hit rate over requests with at least one click. It searches the whole catalog and counts a hit if any clicked item appears in the first K results. CTR and conditional CVR are evaluated on observed logged candidates. AUC gives ties half credit. GAUC averages per-user AUC weighted by eligible impressions for that task and skips users with one class. Undefined metrics become JSON null.

The paper uses industrial impression logs. The project includes artificial request generation and accepts equivalent JSONL snapshots. A review-only table lacks impressions, trigger context and conditional labels. The generator keeps these fields explicit so no fabricated business labels are required to import external data.
