# LazUnirec · 多场景召回与排序

[English](README.md) · [论文](https://arxiv.org/abs/2611.32590) · [方法与公式](docs/method.md) · [数据契约](docs/data.md) · [验证记录](docs/validation.md)

这个 PyTorch 项目实现了 Xiaodong Li 等人的 [LazUnirec: Unifying Retrieval and Ranking in Multi-scenario Industrial Recommendation](https://arxiv.org/abs/2611.32590)。模型把一条请求中的用户历史编码一次，用多个兴趣向量从物品库召回候选，再为每个候选预测点击和转化概率。

## 项目内有什么

- **多场景输入**。支持有触发商品的场景，也支持没有触发商品的场景。每条历史行为都有自己的场景和发生时间。
- **共享历史编码**。历史使用因果注意力。每个召回查询或排序候选只读取历史、触发位置和自身，候选之间互不干扰。
- **任务专属参数**。召回与排序使用各自的 Q、K、V 低秩增量与专属专家，路由器再为每个 token 选择共享专家。
- **联合训练**。按场景与任务估计梯度方向的稳定性，用排序分支的 CTR 分布指导召回，结合采样 softmax、二分类损失与路由正则项。
- **检索与评估**。支持全库分块精确搜索、给定候选打分、请求内 KV 缓存复用、HR@K、AUC、用户加权 GAUC 和消融配置。

## 快速运行

需要 Python 3.11 或更新版本。默认使用 CPU，样例数据由本地生成。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
lazunirec demo --output outputs/demo
```

程序生成 64 个物品和 96 条请求，前 72 条用于训练，后 24 条用于评估。模型保存并重新加载后，会对 3 条无标签请求分别执行候选打分和全库召回。输出保存在 `outputs/demo`。

| 文件 | 内容 |
| --- | --- |
| `queries.jsonl` | 可编辑的请求样例 |
| `predictions.jsonl` | 按输入顺序返回的候选分数 |
| `recommendations.jsonl` | 从全库召回前 10 个物品，再按 CTR 降序排列 |
| `metrics.json` | 训练目标、召回命中率、排序 AUC 和 GAUC |
| `model.pt` | 参数、词表、特征、时间边界和梯度统计量 |

样例运行中，一个候选的结果保留四位小数后如下。

```json
{"item":"sku-37","retrieval":1.1150,"ctr":0.2910,"cvr":0.4408,"ctcvr":0.1283}
```

`retrieval` 是加权内积分数，可能大于 1。`ctr` 表示点击概率，`cvr` 表示点击后的转化概率。`ctcvr` 由两者相乘得到，表示曝光后点击并转化的联合概率。没有点击或没有转化标签的样本不参与 CVR 损失。

## 分步使用

```bash
lazunirec generate --output outputs/data
lazunirec train --catalog outputs/data/catalog.jsonl --data outputs/data/train.jsonl --output outputs/model.pt --epochs 2
lazunirec evaluate --checkpoint outputs/model.pt --data outputs/data/test.jsonl --k 10
lazunirec predict --checkpoint outputs/model.pt --data outputs/data/queries.jsonl --output outputs/scores.jsonl
lazunirec recommend --checkpoint outputs/model.pt --data outputs/data/queries.jsonl --k 10 --chunk 32 --output outputs/top10.jsonl
```

`predict` 接受已有候选列表。`recommend` 直接搜索检查点里的物品库，允许省略候选列表。历史按时间从早到晚排列，事件发生时间与可用时间均须早于请求时间。评估和推理请求须晚于训练标签的最晚可用时间。字段定义和示例见[数据文档](docs/data.md)。

下列脚本比较复用一次请求缓存与逐个重新编码的结果，并打印最大打分差异。

```bash
python examples/compare_cache.py outputs/demo/model.pt outputs/demo/queries.jsonl
```

## 代码与复现范围

从 [data.py](src/lazunirec/data.py) 查看样本与负采样逻辑。在 [layers.py](src/lazunirec/layers.py) 查看注意力隔离、低秩投影与稀疏专家，在 [model.py](src/lazunirec/model.py) 查看共享缓存与两个任务分支。[losses.py](src/lazunirec/losses.py) 实现梯度可靠性加权和列表蒸馏，[pipeline.py](src/lazunirec/pipeline.py) 串联训练、评估和预测。

默认配置使用 2 层 Transformer、32 维隐层和 4 个兴趣查询。[paper.json](examples/paper.json) 提供论文报告的主干配置与训练超参数。可参考[实验说明](docs/experiments.md) 分别关闭蒸馏、低秩增量、专属专家或梯度加权。

训练与评估使用人工请求和静态物品特征。项目验证了请求内缓存复用，未接入论文的工业日志、跨请求缓存服务或专用低精度计算内核。人工数据指标仅用于检查运行流程。项目代码采用 [MIT](LICENSE) 许可。
