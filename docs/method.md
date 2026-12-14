# LazUnirec from request to loss

Source: [Xiaodong Li et al., Sections 2–4.1](https://arxiv.org/html/2611.32590v1). The input is a batch of B requests with H history positions, K retrieval interests, C ranking candidates, model width D and A attention heads. Boolean masks use true for valid entries.

| Paper equations | Implementation | Tensor or operation |
| --- | --- | --- |
| 1 | `sampled_loss` | Per-positive log denominator with one set of negatives per request |
| 2 | `ranking_loss` | Masked BCE with logits of shape `[B,C,2]` |
| 3–6 | `tokens`, `encode`, `retrieve`, `rank` | History, trigger, K queries and C targets |
| 7–8 | `Projections`, `Block`, `isolated_attention` | Shared QKV plus separate low-rank updates per task and projection |
| 9–11 | `SparseExperts` | Always-on private path plus top-k shared SwiGLU experts |
| 12–14 | `Evidence` | First and second moments by scenario, task and probe coordinate |
| 15 | `match` | Weighted maximum over K dot products per item |
| 16–17 | `distill` | KL from a detached CTR distribution to the retrieval distribution |
| 18 | `objective` | Weighted task losses, distillation ramp and router z-loss |

## The structured mask as two operations

The prefix has H history positions and a final trigger. The embedding for an event concatenates ID, projected side data and scenario, followed by a learned projection. Histories receive learned absolute positions. A learned vector stands in for an absent trigger. Each retrieval token starts from the input trigger vector plus one learned query. Ranking tokens start from their own items and the current scenario.

The mask can be evaluated without materializing attention between task tokens. At layer l, store the shared prefix keys and values before updating the prefix. History queries see only earlier valid history and themselves. The trigger sees all valid history and itself. For each tail token, use its task-specific Q/K/V projections and compute the following operations.

```text
prefix_logits = Q_tail @ K_prefix.T
self_logits   = sum(Q_tail * K_tail, feature_axis)
weights       = softmax(concat(mask(prefix_logits), self_logits) / sqrt(D/A))
output        = weights_prefix @ V_prefix + weight_self * V_tail
```

This has exactly one self term and excludes all other task tokens. The dense-mask reference test compares both forward values and gradients. Prefix attention still has quadratic cost in H. Tail attention uses O((K+C)(H+1)) prefix scores plus one self score per token and head. A cache holds the projected prefix at every layer. The last block returns its prefix keys and values directly because no later block reads an updated prefix.

During training the cache stays attached to autograd. At inference the request context is reused first for retrieval, then for ranking. Restrict it to the same model parameters, request, profile, trigger, scenario and history. No cache persists across requests.

## Sharing and specialization

The shared projection computes Q, K and V together. Each task adds an unscaled product of a down and an up projection for each of Q, K and V. The up matrices start at zero. Prefix tokens have no private projection. The prefix uses a dense SwiGLU network. Tail tokens go through a router conditioned on the token, projected profile and scenario, and a task embedding. The router softmax is taken only over its selected experts. Only selected rows are dispatched, then their outputs are accumulated by token. The task-private result is added without a gate. Padding is excluded from dispatch and router regularization.

## Supervision and gradient flow

The paper gives a dot-product retrieval loss and a weighted maximum for listwise distillation. To make training and search consistent, this project uses the weighted maximum for sampled retrieval, exact search and distillation. Interest probabilities come from a linear gate followed by a softmax over K. Catalog vectors combine ID and side data without request context.

For each positive, the loss computes `softplus(logsumexp(negative_scores) - positive_score)`. Other positives never enter that denominator. Positive terms are averaged in each request. Ranking separately averages click and observed post-click conversion terms within the request, then sums the two task means. Unknown labels do not contribute.

The gradient probe is the last attention output matrix, shared by both tasks. On step one and every configured interval thereafter, the trainer uses `autograd.grad` on each active scenario/task mean without updating optimizer gradients. It normalizes the flattened direction and maintains elementwise exponential moving averages of the direction and its square. First observations initialize both moments directly. Zero gradients are skipped.

```text
variance    = max(second - first², 0)
evidence    = min(cap, 1 / sqrt(variance + 1e-8))
reliability = 1 - 1 / (1 + mean(evidence))
weight      = clip(reliability / active_batch_mean, 0.8, 1.2)
```

Each active request/task observation contributes to the denominator. The weights stay detached. Weighted losses are averaged over eligible requests per task and summed. When probing is disabled, both weights are one.

Distillation normalizes valid candidates **within a request**. Ranking CTR logits are detached before softmax. Retrieval representations and their interest probabilities receive gradients through the student. The loss uses the mean request KL, a linear warmup of its coefficient, and the mean squared log-sum-exp of router logits over valid tail tokens and layers. A single-candidate list has zero KL. The router penalty does not introduce candidate-to-candidate attention.
