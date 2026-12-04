# 清洗数据后的重训与评测（v3_clean，2026-11-10）

本流程用于重建早期带标记文本的结果。2026-11-12 的完整运行见[实验记录](#实验记录2026-11-12)。本轮主要改动：

1. **数据清洗**：`data/flickr30k.py` 现在剥离 Flickr30k-Entities 标注
   `[/EN#<id>/<type> ...]`，只保留短语文本。训练、评测、反事实标签三处共用
   同一个读取函数。编码器训练配置、标签 manifest 和编码器评测 JSON 均记录
   `caption_preprocessing = flickr30k_entities_markup_stripped_v1`。
2. **短文本规则**：BOS 不参与聚合；内容 token 不足 8 个时保留 EOS，仍不足
   8 个才循环复用最远点采样（FPS）的种子。`duplicate_unit_mask` 标记重复单元；
   相关正则和评测诊断排除这些样本，检索评测仍保留所有文本。
3. **RVQ 改成真正的 SimVQ 参数化**：基码本 `B` 是冻结 buffer（k-means 初始化），
   只训练线性映射 `W`（初始单位阵）。checkpoint 记录
   `codebook_parameterization = simvq_frozen_basis_v1`。

## 一键运行

```bash
cd /home/yuhualong/SSQA
CUDA_VISIBLE_DEVICES=0 PY=/home/yuhualong/.conda/envs/yhl_3.12/bin/python \
  ./scripts/run_clean_v3.sh all
```

也可以分阶段跑（已完成的阶段会因输出目录非空而拒绝覆盖，这是有意的）：

```bash
./scripts/run_clean_v3.sh encoder encode_eval rvq rvq_eval
./scripts/run_clean_v3.sh labels importance
./scripts/run_clean_v3.sh anchor grid
```

控制台日志追加到 `artifacts/logs/pipeline_v3/<stage>.log`。

## 各阶段显存与耗时

实测（RTX 4090 24 GB，batch 64，单卡）：所有阶段峰值显存 **≤ 1.3 GiB**，
主要开销是冻结的 CLIP 前向，与 batch 基本无关；24 GB 显卡不会不够用。
耗时是按旧日志推算的量级，按你的卡空闲程度浮动。

| 阶段 | 显存峰值 | 预计耗时 | 输出 |
|---|---:|---:|---|
| encoder 训练 20 epoch | ~1.3 GiB | ~2.5 h | `clip_semantic_unit_ckpt_clean_v3/` |
| encoder 评测（1000 图/5000 文） | ~1.1 GiB | ~2 min | `artifacts/evaluations/encoder/test_retrieval_v3_clean.json` |
| RVQ 训练 20 epoch | ~1.2 GiB | ~1.5 h | `rvq_simvq_ckpt_clean_v3/` |
| RVQ stage sweep | ~1.1 GiB | ~3 min | `artifacts/evaluations/rvq/test_stage_sweep_v3_clean.json` |
| 反事实标签 100k×2 状态 | ~0.8 GiB | ~4 h | `importance_labels_v3_clean/`（约 13 GB） |
| 重要度训练 + 三个评测 | ~1 GiB | ~1 h | `importance_ckpt_v3_clean/`、`artifacts/evaluations/importance/*_v3_clean.json` |
| 全局锚点训练 12 epoch | ~1.2 GiB | ~1 h | `global_anchor_ckpt_v3/` |
| 主网格 5 预算×4 信道×5 策略×10 实现 | ~0.9 GiB | ~10 h（可中断 `--resume`） | `artifacts/transmission/protected_rate_sweep_v3_clean.json` |

总计约 20 小时单卡时间。建议顺序跑；主网格最久，可以最后单独跑，中断后
重新执行同一命令即续跑。

## 每一步会记录什么

- 训练：`run_config.json`（参数 + 环境版本 + GPU 型号 + 数据指纹）、
  `train_log.jsonl`（逐轮训练与验证指标，含 `short_text_fraction`、
  `perplexity`）、`summary.json`。
- 标签：`manifest.json`（含 `caption_preprocessing` 与上游 checkpoint
  SHA-256）、`generation_log.jsonl`。
- 评测：指标 JSON 带 checkpoint 指纹、划分指纹与 `caption_preprocessing`；
  主网格另有 `_report/` 下的 CSV 与曲线。
- 控制台：`artifacts/logs/pipeline_v3/`。

## 实验记录（2026-11-12）

本轮训练和标签生成完成。测试使用 Flickr30k 自定义划分的 1000 张图、5000 条描述。
正式信道网格完成 **1002/1002**：5 个预算 × 4 个信道条件 × 5 种策略 × 10 次信道实现，另有 2 个不匹配预算的无信道参考。
上下游使用同一版本的最佳检查点；核对了模型与划分指纹、发送比特和配对统计。

| 阶段 | 实际 / 计划轮数 | 最佳轮次 | 完成状态与代表性指标 |
|---|---:|---:|---|
| [语义单元编码器](../artifacts/logs/pipeline_v3/structured/encoder/train_log.jsonl) | 18 / 20 | 14 | 正常早停；最低验证 loss 0.15451 |
| [局部 RVQ-SimVQ](../artifacts/logs/pipeline_v3/structured/rvq/train_log.jsonl) | 5 / 20 | 1 | 正常早停；最低验证 loss 0.33397 |
| [反事实标签](../artifacts/logs/pipeline_v3/structured/labels/manifest.json) | — | — | 100,000 个样本 × 2 个状态，200,000 条状态记录、391 个分片 |
| [任务重要度预测器](../artifacts/logs/pipeline_v3/structured/importance/training_log.jsonl) | 13 / 16 | 10 | 正常早停；保存的最佳模型验证选模分数 0.55646 |
| [全局锚点](../artifacts/logs/pipeline_v3/structured/anchor/train_log.jsonl) | 12 / 12 | 12 | 跑满；最低验证 loss 1.55141 |

### 表示、量化与重要度

- [编码器](../artifacts/evaluations/encoder/test_retrieval_v3_clean.json#L64-L90)：干净 CLIP 全局特征 Rsum **507.12**，局部单元 **462.92**，融合 **509.00**。相较全局特征，融合的图→文 R@1 降低 **4.00 个百分点**，文→图提高 **2.64 个百分点**；不能描述为双向均提升。短文本种子复用占训练约 **2.75%**、验证约 **2.87%**、测试 **2.44%**（122/5000）。
- [分层量化](../artifacts/evaluations/rvq/test_stage_sweep_v3_clean.json#L54-L164)：仅用局部单元时，1 层 → 8 层的 Rsum 为 **285.52 → 437.62**。8 层硬分配码字覆盖率跨层平均为图像 **60.55%**、文本 **63.82%**，不能用软分配 perplexity 代替。保留干净全局、仅量化局部时，融合 Rsum 为 **499.58**；再量化全局锚点，无信道参考降为 **469.98**（−29.60）。这两个参考不是同预算信道基线。
- [重要度排序](../artifacts/evaluations/importance/importance_eval_v3_clean.json#L6-L37)：在标签内部验证集，预测的最佳下一动作 Top-1 为 **34.42%**，随机期望 **8.43%**；NDCG@4 为 **0.7355**，注意力基线 **0.5434**。
- [完整候选库分配](../artifacts/evaluations/importance/full_pool_retrieval_v3_clean.json#L45-L75)：在 25% / 50% / 75% 的局部索引预算下，重要度分配相对均匀的 Rsum 增益分别为 **+34.50 / +26.42 / +16.20**。这项诊断保留了未计费的干净全局特征，不能据此计算端到端节省的比特。

### 正式信道结果

下表为实际发送 **2048 bit/对象** 的结果，图像与文本各自按对象计费，五种策略使用相同的实际发送量。Rsum 为双向 Recall@1/5/10 六项之和（0–600）。

| SNR / 额外 IID 丢包 | 重要度 + 保护 Rsum | 均匀 + 保护 Rsum | 配对增益 [95% CI] |
|---|---:|---:|---:|
| 20 dB / 0% | 474.02 | 445.07 | +28.96 [28.17, 29.74] |
| 10 dB / 0% | 435.83 | 403.97 | +31.85 [30.01, 33.70] |
| 20 dB / 30% | 421.49 | 384.72 | +36.78 [34.35, 39.21] |
| 10 dB / 30% | 379.41 | 342.71 | +36.70 [35.45, 37.95] |

- 全部 20 个预算/信道点，重要度策略的平均 Rsum 都高于均匀、注意力、随机策略。配对区间只反映固定模型和测试集下的信道随机性，是逐点区间，不含训练种子或数据抽样不确定性。
- 10 dB / 30% / 2048 bit 时，相比仅关闭局部重复保护的同重要度策略，Rsum 提升 **111.40 [109.49, 113.31]**；20 dB / 0% / 2048 bit 时两者 Rsum 相同。局部重复的收益依赖信道条件。
- 20 dB / 0% 时，重要度策略从预算上限 2048 提高到 3072 bit 后，Rsum 从 **474.02** 降到 **461.88**，配对差 **−12.14 [−13.21, −11.08]**。退化原因待诊断，不能用这组测试结果直接定 STOP 门限。
- 本轮未启用 STOP 或重传，未验证跨模态修复。冻结基与文本清洗同时变更，不能从新旧结果单独归因 SimVQ 改动。

数据来源：[主网格原始结果](../artifacts/transmission/protected_rate_sweep_v3_clean.json) · [指标汇总](../artifacts/transmission/protected_rate_sweep_v3_clean_report/summary.csv) · [配对差值](../artifacts/transmission/protected_rate_sweep_v3_clean_report/paired_differences.csv) · [Rsum 曲线](../artifacts/transmission/protected_rate_sweep_v3_clean_report/rate_rsum.png)。

**RVQ 日志勘误：** 本轮历史控制台进度条把从 epoch 开始累积的指标除以固定日志间隔，导致后段显示虚高。存档 [JSONL](../artifacts/logs/pipeline_v3/structured/rvq/train_log.jsonl) 的整轮均值正确：最佳轮的训练/验证软分配 perplexity 为 **171.56 / 167.47**。后续进度条按本轮已处理的 batch 数求均值；这不改变训练、选模或已有指标，不需要重跑。原始日志保留，归档的结构化记录为原文件副本。
