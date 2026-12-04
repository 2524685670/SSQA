# 当前结果入口与输出归档（2026-10-15）

> **2026-11-10 更正：本文一切数值均作废，待新流程重跑后替换。**
> 上游所有实验的数据读取未剥离 Flickr30k-Entities 的标注标记
> （`[/EN#<id>/<type> ...]`），标记被送入 CLIP tokenizer：平均 token 长度
> 从 15.9 增至 60.0，测试集 892/5000 条描述被 77 token 截断。仅此一项，
> 零样本 CLIP 的 Rsum 就从 507.12 降到 431.58。编码器、RVQ、重要度、
> 全候选库检索与 1002 项主网格都建立在该输入上，因此**相对结论与绝对
> 数值都不能继续引用**。原始结果 JSON 与 SHA-256 溯源按要求保留不改。

已按用户批准的 **A** 完成清理：删除 141 个重复、旧口径或过期输出，归档 148 个有用文件；**B 中 8 个历史原始 JSON 保留**。模型、训练结构化日志和训练标注维持原路径。随后已同步六个评测入口的默认输出目录，详见 [输出路径约定](output_paths.md)。原始结果内容保持不变，文件内部的旧路径属于历史来源信息，不应直接编辑，否则会破坏 SHA-256 溯源。

- [当前干净数据实验：完成度、指标和运行命令](pipeline_v3_clean.md)（下方仍为历史记录）
- [归档目录索引](../artifacts/README.md)
- [旧路径到新路径映射及文件指纹](../artifacts/relocation_index.json)
- [清理执行记录](cleanup_completed_2026-10-15.md)
- [项目图文说明](project_overview/README.md)

| 内容 | 当前位置（相对项目根目录） |
|---|---|
| 编码器测试 | `artifacts/evaluations/encoder/test_retrieval.json` |
| 局部 RVQ 分层测试 | `artifacts/evaluations/rvq/test_stage_sweep.json` |
| 重要度与完整候选库评测 | `artifacts/evaluations/importance/` |
| 1002 项正式主网格 | `artifacts/transmission/protected_rate_sweep.json` |
| 20 dB / 0% 最新 STOP 测试 | `artifacts/transmission/protected_stop_quality_first_sweep.json` |
| 10 dB / 0% 最新 STOP 测试 | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep.json` |
| 10 dB / 30% 最新 STOP 测试 | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep.json` |
| 20 dB / 30% 最新 STOP 测试 | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep.json` |
| 冻结阈值的当前验证来源 | `artifacts/calibration/` |
| 质量优先规则的原始重选来源 | `artifacts/calibration/provenance/stop_calibration_actions_add_extended.json` |
| 训练 / 评测 / 校准控制台 | `artifacts/logs/training/`、`artifacts/logs/evaluation/`、`artifacts/logs/calibration/` |
| 保留的历史原始测量 | `artifacts/history/` |

以下命令仅重建正式报告，不训练、不重新评测、不更改已有模型：

```bash
cd /home/yuhualong/SSQA
python scripts/eval_protected_transmission.py --report-only \
  --output artifacts/transmission/protected_rate_sweep.json
```

如需续跑最新 20 dB / 0% STOP 测试，显式使用迁移后的路径（已有完整结果将跳过已完成项）：

```bash
mkdir -p artifacts/transmission artifacts/logs/evaluation
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_protected_transmission.py \
  --stop-calibration artifacts/calibration/stop_calibration_quality_first.json \
  --policies predicted,predicted_stop_shared,predicted_stop_split \
  --bit-budgets 1024,1536,2048,2560,3072 \
  --snrs 20 --iid-losses 0 --realizations 10 \
  --resume --resume-from artifacts/transmission/protected_rate_sweep.json \
  --output artifacts/transmission/protected_stop_quality_first_sweep.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_stop_quality_first_test_console.log
```

首次运行文档中的 `tee` 命令前，可统一创建日志目录：

```bash
mkdir -p artifacts/logs/training artifacts/logs/evaluation artifacts/logs/calibration
```

以上为当前结果入口。下文保留各阶段研究与操作记录；第 7 节起包含已完成、已被后续方案替代的历史网格和旧进度描述，**不是待执行任务清单**。历史命令仅说明当时的实验方法；已删输出不能再作为输入。重新研究旧方案时应指定新输出位置，不能覆盖保留的历史原始 JSON。

---

# SSQA clean training and task-utility importance pipeline

This is the only supported pipeline. Every stage uses an explicit Flickr30K
split, keeps only `best/` and `last/`, and writes JSON/JSONL logs. Run the
commands in order because every later artifact records the SHA-256 fingerprint
of its frozen dependencies.

## 1. Semantic-unit encoder

The encoder excludes CLIP boundary tokens when possible, supports all captions
of one image as positives, discourages redundant units, and selects the best
checkpoint using the validation split.

```bash
cd /home/yuhualong/SSQA
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --output-dir clip_semantic_unit_ckpt_clean_v2 \
  --epochs 20 --batch-size 64

CUDA_VISIBLE_DEVICES=0 python scripts/eval_head_ablation.py \
  --checkpoint clip_semantic_unit_ckpt_clean_v2/best \
  --output-json artifacts/evaluations/encoder/test_retrieval.json
```

The training log is `clip_semantic_unit_ckpt_clean_v2/train_log.jsonl`.
Inspect `semantic_unit_diagnostics` in the test result as well as retrieval
Recall. Effective rank should increase and mean absolute pairwise cosine should
decrease relative to the old encoder.

## 2. Task-aware RVQ-SimVQ

The frozen semantic encoder supplies targets. The retrieval loss is applied to
a randomly sampled RVQ prefix and directly updates selected codebook vectors;
validation covers stage 1, the midpoint and the full prefix.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_rvq_simvq.py \
  --checkpoint clip_semantic_unit_ckpt_clean_v2/best \
  --output-dir rvq_simvq_ckpt_clean_v2 \
  --epochs 20 --batch-size 64

CUDA_VISIBLE_DEVICES=0 python scripts/eval_rvq_simvq.py \
  --encoder-checkpoint clip_semantic_unit_ckpt_clean_v2/best \
  --rvq-checkpoint rvq_simvq_ckpt_clean_v2/best \
  --stage-sweep \
  --output-json artifacts/evaluations/rvq/test_stage_sweep.json
```

The log is `rvq_simvq_ckpt_clean_v2/train_log.jsonl`. The stage sweep is the
main acceptance check: retrieval should improve as more prefixes arrive, while
the full RVQ result should stay close to the clean semantic-unit result.

## 3. Fresh V3 counterfactual labels

V3 randomly samples training images before truncation. Each row contains the
original semantic units, current prefix reconstruction, candidate next-stage
vector, both modality prefix counts, and frozen-receiver counterfactual gains.
Do not reuse V2 labels.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/build_counterfactual_labels.py \
  --encoder-checkpoint clip_semantic_unit_ckpt_clean_v2/best \
  --rvq-checkpoint rvq_simvq_ckpt_clean_v2/best \
  --output-dir importance_labels_v3 \
  --max-samples 100000 --states-per-sample 2 \
  --batch-size 32 --action-batch-size 128 --shard-size 512
```

Do not add `--overwrite` for a full run. Without it, an accidental second
launch fails safely instead of deleting a completed label directory.

Generation progress is saved in
`importance_labels_v3/generation_log.jsonl`. The manifest fingerprints the
encoder, RVQ, and split file.

## 4. Joint image/text importance predictor

The predictor ranks all 16 legal image/text actions in one list. This makes its
scores comparable under one shared transmission budget. Training is
shard-aware, avoiding repeated loading of multi-megabyte label shards.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_counterfactual_importance.py \
  --labels-dir importance_labels_v3 \
  --output-dir importance_ckpt_v3 \
  --epochs 16 --batch-size 64

CUDA_VISIBLE_DEVICES=0 python scripts/eval_counterfactual_importance.py \
  --checkpoint importance_ckpt_v3/best \
  --labels-dir importance_labels_v3 \
  --output artifacts/evaluations/importance/importance_eval_v3.json \
  --batch-size 64
```

Use the `joint_*` metrics as the primary label-level result. Predicted gain must
exceed random gain; joint Top-1/Top-3 and NDCG should exceed their random
baselines. Per-modality metrics remain diagnostic only.

## 5. Required equal-budget end-to-end test

This is the final acceptance test. It greedily recomputes V3 scores after every
selected packet and compares predicted, uniform, attention, and random policies
with exactly the same total number of packets.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_importance_allocation.py \
  --checkpoint importance_ckpt_v3/best \
  --budget-ratios 0.25,0.50,0.75 \
  --batch-size 40 --max-batches 0 \
  --output artifacts/evaluations/importance/allocation_eval_v3_full.json
```

The per-batch audit trail is saved beside the output JSON with a
`_batches.jsonl` suffix. The V3 module is accepted
only when predicted allocation consistently improves frozen-receiver utility
over uniform and random at one or more constrained budgets without a material
regression at the others.

## 6. Full-candidate retrieval check

The equal-budget test above is deliberately an in-batch allocation test.  It
must not be reported as standard Flickr30K Recall@K.  Use the full-pool script
to evaluate one copy of each of the 1000 test images against all 5000 captions:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_importance_full_retrieval.py \
  --checkpoint importance_ckpt_v3/best \
  --budget-ratios 0.25,0.50,0.75 \
  --policies predicted,uniform,attention,random \
  --ks 1,5,10 --batch-size 40 \
  --image-chunk-size 64 --text-chunk-size 512 \
  --output artifacts/evaluations/importance/full_pool_retrieval_v3.json
```

This is a paired-source protocol because the V3 predictor is cross-modal.  A
unique image uses caption ordinal 0 only as sender-side allocation context;
each caption uses its paired image.  The retrieval scorer sees only transmitted
representations and searches the complete candidate pool.  Every gallery
object receives exactly the same prefix packet count under every policy.  The
result therefore measures full-pool retrieval under fair local-prefix
control, but it must not be described as a partner-free unimodal allocator.
This older evaluation still feeds clean global CLIP features to the receiver.
It is an oracle for the new channel experiment, not a channel-robustness result.

## Channel model

`channels/rayleigh_packet_channel.py` provides CRC-detected block-Rayleigh
packet loss with header/CRC overhead, coding rate, coding gain and independent
retransmissions. It reports realized erasure rate, attempts, transmitted bits,
payload goodput, and conditional packet-error probability. Coding gain is an
explicit link abstraction; a future bit-exact codec experiment should replace
it when a concrete FEC design is selected.

## 7. B 方案 V2：完整锚点分组、可计费重复保护和前缀依赖调度

2026-09-23 更新：发现 V1 的完整候选库评测直接使用量化全局向量做点积，
与训练任务头中的归一化余弦评分不一致。现已统一归一化，零向量保持为零。
V1 旧结果保留，但其量化损失和信道退化数值不能直接用于新旧方法比较。
可以先用原检查点重新测量修正后的无信道基线，无需训练：

```bash
cd /home/yuhualong/SSQA
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python scripts/eval_protected_transmission.py \
  --anchor-checkpoint global_anchor_ckpt_v1/best --baselines-only \
  --output artifacts/transmission/experiments/v1_corrected_cosine_baselines.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v1_corrected_console.log
```

V2 默认将全局锚点从 8 级扩为 16 级（256 码字/级）。用 V1 初始化时，
复制并冻结原 8 级，在残差上初始化和训练新增的 8 级。编码器、局部 RVQ 和
重要度检查点复用。训练始终优化完整锚点，使用重建、余弦、检索任务损失，
并对齐原全局分支和融合任务头的图文候选分数分布。软目标蒸馏采用
[Hinton 等人的软目标蒸馏方法](https://arxiv.org/abs/1503.02531)
中的温度缩放 KL 和 T² 梯度补偿，这里分别用于图→文、文→图分布。
默认学习率 2e-5，并采用余弦衰减。初始化的 epoch 0 也参与最佳模型选择。
如后续优化没有改善验证损失，best 可以保留 epoch 0。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_global_anchor.py \
  --init-from global_anchor_ckpt_v1/best \
  --output-dir global_anchor_ckpt_v2 --stages 16 \
  --epochs 12 --batch-size 64 --lr 2e-5 \
  2>&1 | tee -a artifacts/logs/training/global_anchor_v2_train_console.log
```

训练日志为 `global_anchor_ckpt_v2/train_log.jsonl`，配置为 `run_config.json`。
只有 `best/`、`last/` 两个模型目录。输出目录非空时拒绝重复训练，避免覆盖。
省略 `--init-from` 可从头初始化；`--tune-initial-stages` 可解除复制层的冻结，
但当前建议保持默认冻结。

完整锚点的所有索引打进一个包，默认独立发送 3 份，收到任一 CRC 正确副本即可
恢复整个锚点。默认 16×8=128 比特索引，加 16 比特包头、16 比特 CRC 后，
三份共 480 比特。V1 是 8 个分立阶段包、每包 80 比特，共 640 比特。
V2 增加了全局量化的有效载荷，因此无信道编码精度的改善包含码率提升的贡献；
传输对照通过相同的总线上比特预算控制成本。

局部语义依然逐级发送并严格按已收到的连续前缀解码。三个保护档位现在表示
1/2/3 份实际发送，每份都计入比特并独立经过块瑞利衰落和随机丢包。
不再给档位附加人为的 2/4 dB 编码增益。重复发送是包级冗余，不是 LDPC/Polar
编码器；独立副本假设对应时间/频率分集，不能外推到完全相关衰落或突发丢包。

调度的近似目标为 `sum_s value_s × product_{j<=s} P(receive_j)`。
新增增强层须乘此前缀成功概率；保护基础层则计入它能保住的所有后续层收益。
V3 是排序监督模型，其权重不是校准后的绝对任务损失。调度保留这一近似的明确
边界，并维持与 V3 训练时一致的上下文默认值。全局包、清单和局部副本共用
`--bit-budgets` 的绝对预算；不再用含义易变的局部包比例作为线上总预算。

先运行小候选库接口检查：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_protected_transmission.py \
  --anchor-checkpoint global_anchor_ckpt_v2/best --max-images 20 \
  --bit-budgets 2048 --snrs 10 --iid-losses 0.3 --realizations 1 \
  --policies predicted,uniform,predicted_no_uep \
  --output artifacts/transmission/smoke/protected_smoke.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_smoke_console.log
```

然后运行 1000 图/5000 文本完整候选库。默认 3 个信道随机实现，汇总均值、样本
标准差和逐随机实现配对的策略差值。每个对象的随机数按对象 ID 固定，换策略、
副本数或批大小不会错位。不同随机实现只改变信道，随机分配基线本身固定。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_protected_transmission.py \
  --anchor-checkpoint global_anchor_ckpt_v2/best \
  --bit-budgets 2048 --snrs 10,20 --iid-losses 0,0.3 --realizations 3 \
  --policies predicted,uniform,attention,random,predicted_no_uep \
  --output artifacts/transmission/experiments/protected_full_pool.json \
 2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_eval_console.log
```

`predicted_no_uep` 使用同一个重要度模型和相同总预算，但局部包只能发送 1 份；
全局锚点保护一致。这一对照分离局部保护与重要度分配的作用。`uniform` 是
各单元等权的同一调度器，其余策略分别使用注意力和固定随机权重。
Oracle 与无信道量化基线都使用全部局部层，专门诊断锚点编码，不能当作同预算
信道对照。发送端仍使用已知配对模态作上下文，接收端只使用收到的索引。

结果 JSON 和同名 JSONL 会记录：协议/评分版本、代码与检查点 SHA-256、各档位
局部包数、基础层保护数、锚点丢失率、基础层丢失率、收到却因前缀断裂而不能使用
的包数、总比特、重复副本数、重传反馈开销、载荷 goodput 和可解码载荷 goodput。
`summary` 汇总重复试验，`paired_differences` 给出重要度策略相对各对照的差值。
3 次重复仅提供初步稳定性信息，不能自动视为统计显著。

可选有限重传使用 `--max-retransmissions 1 --retry-budget-bits 256`，采用独立的
额外预算；每个数据包最多补发一次，每次计入 32 比特 NACK。锚点优先，局部重传
须先满足前序已收到，避免给无法解码的后续层浪费预算。时延按发送比特/链路速率
加每次顺序重传 RTT 估计。清单及反馈仍采用已计费可靠控制信道假设，CRC 为理想
检错模型；未模拟控制信道失败，也未实现跨模态纠错与任务验收协议。

### 多预算正式评测、置信区间与续跑

模型沿用已训练好的 V3 重要度和 V2 全局锚点。本轮只扩展评测，默认五个预算
`1024,1536,2048,2560,3072` bit/对象、SNR `10,20`、额外 IID 丢包率 `0,0.3`，
每个条件固定模型进行 10 次独立信道实现。共 1000 组信道评测和 2 个无信道参考。
现有 `protected_full_pool.json` 中 60 组信道结果及 2 个参考可在兼容性校验后复用，
剩余需计算 940 组信道结果。运行量约为上一轮的 16 倍，不需要重新训练。

激活原 Conda 环境，在项目根目录运行（同一命令可在中断后再次运行）：

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_protected_transmission.py \
  --checkpoint importance_ckpt_v3/best \
  --anchor-checkpoint global_anchor_ckpt_v2/best \
  --bit-budgets 1024,1536,2048,2560,3072 \
  --snrs 10,20 --iid-losses 0,0.3 --realizations 10 \
  --policies predicted,uniform,attention,random,predicted_no_uep \
  --resume \
  --output artifacts/transmission/protected_rate_sweep.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_rate_sweep_console.log
```

`--resume` 优先恢复本轮输出；首次运行时才从 `--resume-from` 导入旧记录。
检查模型 SHA-256、协议、评分、划分、Recall K、上下文、批大小等参数，避免混合
不同实验。只允许经过核对的旧评测脚本版本升级，其他未知源码变更拒绝复用。
旧记录只保存了四份源码指纹；本轮扩展记录了更多依赖文件，完整保存导入来源。
旧 JSON、旧模型保持原样。每完成一组就原子保存 JSON，并记录 JSONL；
续跑从 JSON 重建 JSONL 并跳过已完成组。中断时未完成的单组重新计算，
图像/文本编码也会重新执行。输出锁阻止两个进程同时写入同一份结果。
恢复同一输出时只能保留或扩大已有网格，不能缩小网格而丢弃旧结果。

新增 `summary` 和 `paired_differences` 的 `n/mean/sample_std/ci95_low/ci95_high`。
95% 区间为 `mean ± t(0.975,n−1) × std/√n`，策略差先按同一信道实现相减，
再计算区间，不能把两条独立误差条直接相减。单次结果没有可估计的标准差/区间。
区间只描述固定测试集和固定模型下的信道随机性，不代表数据集抽样或训练种子的
不确定性；属于逐点区间，未做多重比较校正，不自动生成“全部显著”的结论。

每个预算完成后及全流程结束后，自动在 `protected_rate_sweep_report/` 导出：

- `summary.csv`：检索指标及两模态实际比特、goodput、关键包丢失率、时延等。
- `paired_differences.csv`：predicted 相对各策略的配对差值和 95% 区间。
- `rate_rsum`、`rate_i2t_R1`、`rate_t2i_R1` 的 PNG/PDF：按信道条件分面，带误差条。
- `report_info.json`：完整性、统计定义和协议假设。

曲线横轴是预算上限，实际发送比特另存表格。局部包以 40 bit 为步长，
预算不能整除包长时会剩余少量比特；部分策略也可能因候选用尽而提前停止。
因此比较时同时检查实际使用量，不能默认每个预算都恰好用满。
两条无信道水平参考使用全部局部层，图中明确标记为非同预算参考。
`predicted_no_uep` 仅取消局部重复保护，全局锚点仍重复三份。

运行途中或运行结束后，可独立重建表格和图，不加载模型、不占用 GPU 评测：

```bash
python scripts/eval_protected_transmission.py --report-only \
  --output artifacts/transmission/protected_rate_sweep.json
```

绘图依赖当前环境已有的 SciPy 和 Matplotlib。中间报告带 `running` 状态及实际
完成次数，不会把 3 次或未配对的结果当作 10 次完整结果。

### 验证集校准 STOP/保留预算动作

V3 的 `task_gain=softplus(logits)` 始终为正，主要由相对排序目标监督，
不是已校准的绝对任务损失。新增 STOP 与新增局部 RVQ 层、增加重复副本竞争：
对候选动作计算原有的 `expected_surrogate_gain / extra_wire_bits`，仅在其最大值
严格大于阈值 `lambda` 时执行；等于阈值时停止。停止对每个对象独立生效，
一旦停止便不再加入本次分配。锚点、清单和各单元基础层是固定最低发送要求；
停止仅作用于之后的可选动作。预算是上限，保留的比特不填充发送、不计入实际成本。

这一步校准的是“如何使用分数做停止决策”，通过验证集的端到端检索质量选阈值，
并不把原分数转换成绝对任务损失，也不保证任意预算下测试性能严格单调。
之前测试集上的高预算下降只是触发诊断的线索；阈值不能由那个测试拐点指定。

校准用 `flickr30k_custom_val.txt` 的全部 1000 图/5000 文本，代码检查整个划分
与训练、测试图像无交集。候选阈值为 `0,0.001,0.003,0.01,0.03,0.1`，
每个信道条件只选一个阈值，图像/文本和全部预算共享，避免逐预算调参。
阈值 0 精确恢复原分配逻辑。每个阈值在相同随机信道实现上比较，先排除任何
预算下验证集平均 Rsum 比零阈值低超过 1.0 分的候选，再选择跨预算平均 Rsum
最高的候选；距最高值不超过 0.5 分时选实际平均发送比特更少的候选。
两个容差分别由 `--stop-max-validation-drop` 和 `--stop-tie-tolerance` 指定，
应在查看新测试结果前固定。没有有益候选时允许返回阈值 0。

先校准，不需要重新训练网络；6 阈值 × 5 预算 × 4 信道 × 3 实现，共 360 组：

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_protected_transmission.py \
  --calibrate-stop \
  --bit-budgets 1024,1536,2048,2560,3072 \
  --snrs 10,20 --iid-losses 0,0.3 --realizations 3 \
  --stop-threshold-grid 0,0.001,0.003,0.01,0.03,0.1 \
  --resume --output artifacts/history/stop_calibration.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_stop_calibration_console.log
```

校准结果的 `threshold_calibration.selected` 保存四个信道条件的阈值、完整候选
分数、各预算配对差值、平均实际比特和是否选中正阈值网格上界。选择集的置信区间
仅作描述，正式判断改善仍需独立测试集。若选中网格上界，应在验证集上扩展网格
后重新校准，不根据测试指标调整候选。新网格用新的输出路径保存。

校准完整结束后再运行正式测试。`predicted_stop` 是冻结阈值的新策略，`predicted`
保留为不启用停止的对照；原 uniform/attention/random/无局部 UEP 对照也保留。
新增每个条件 10 次实现，共 200 组；经过审计的旧无 STOP 1002 项可复用。

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_protected_transmission.py \
  --stop-calibration artifacts/history/stop_calibration.json \
  --policies predicted_stop,predicted,uniform,attention,random,predicted_no_uep \
  --bit-budgets 1024,1536,2048,2560,3072 \
  --snrs 10,20 --iid-losses 0,0.3 --realizations 10 \
  --resume --resume-from artifacts/transmission/protected_rate_sweep.json \
  --output artifacts/transmission/protected_stop_sweep.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_stop_eval_console.log
```

两条命令均支持原命令续跑。正式测试检查校准文件完整性、阈值是否由其验证记录
选出、模型/代码指纹、协议参数和测试图像隔离；未校准的信道条件拒绝外推。
已包含 STOP 结果的文件只有阈值配置及校准指纹完全一致才允许续跑，避免混用。

新增指标：`stop_rate`、`unused_bits_per_object`、`threshold_reserved_bits_per_object`、
`budget_utilization`、`stop_threshold`。`unused_bits` 包含包长取整的余数，
`threshold_reserved_bits` 只在有可付费候选但主动 STOP 的对象上统计。
表格增加 `predicted_stop_minus_predicted` 等配对比较，应同时看任务质量和实际
发送量；同预算上限不意味着相同实际码率。原数据没有新 STOP 诊断字段，导入时
保留为缺失，不能把缺失值误当作新测量。结果、CSV、PNG/PDF及控制台日志均保存。

### 第二轮：仅验证集阈值细扫及动作诊断

第一轮粗扫已完成。当前默认阈值网格加密为
`0,0.003,0.004,0.005,0.006,0.007,0.008,0.009,0.01`。
阈值选择规则、各预算的退化容差以及停止决策逻辑保持一致；这轮先在验证集上
诊断共同阈值，不自动改成新增层/保护两套阈值，也不自动启动测试集评测。

动作诊断记录停止时“若继续执行，当前最优动作是什么”，包括新增 RVQ 残差层
或增加保护副本，以及对应的 RVQ 层号（从 1 开始）。它不是全部后续动作的
反事实轨迹，也不能单独证明被拒绝的某类动作导致任务退化。
两类停止率都以该模态对象总数为分母，相加等于停止率。
同时记录两类合法候选在停止时各自的最大每比特收益，缺少合法候选时不计入
该类均值，`count=0, mean=null`；无停止时也不伪造零收益观察。

这次使用新输出路径，不覆盖第一轮结果。为了让零阈值和各阈值都具有完整的
动作诊断，重新计算 9 阈值 × 5 预算 × 4 信道 × 3 实现 = 540 组验证集结果。
原始文件没有新增诊断，不把它们混入本轮。

```bash
cd /home/yuhualong/SSQA
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_protected_transmission.py \
  --calibrate-stop \
  --bit-budgets 1024,1536,2048,2560,3072 \
  --snrs 10,20 --iid-losses 0,0.3 --realizations 3 \
  --stop-threshold-grid 0,0.003,0.004,0.005,0.006,0.007,0.008,0.009,0.01 \
  --resume --output artifacts/calibration/stop_calibration_fine.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_stop_fine_console.log
```

运行后查看 `stop_calibration_fine_report/`：

- `calibration_candidates.csv`：候选阈值是否满足各预算退化约束、是否选中、
  跨预算任务质量/实际比特、各预算相对零阈值的配对 Rsum 差值与区间。
- `stop_action_diagnostics.csv`：每组、每模态的停止类型数量、基础层保护被拒绝
  数量、收益均值及其有效样本数、停止动作的层级直方图和已发送局部包的层级
  直方图。数组第一个元素对应 RVQ 第 1 层。包含每次信道实现的记录，但发送计划
  本身是确定性的，不能把重复记录当成独立的分配样本。
- `summary.csv` 新增 `stop_before_add_rate`、`stop_before_protect_rate`、
  `stop_before_protect_base_rate`、`optional_add_actions` 和 `protection_actions`。
  两个 action 计数不含强制发送的基础层与锚点，保护动作每额外副本算一次。

每个预算完成后保存中间诊断；完整校准结束后导出候选选择表。
JSON/JSONL 和控制台日志继续逐组保存，原命令可续跑。
这批验证集结果用于判断细网格是否足够，或是否需要按动作类型分开校准；
结论确定后再冻结参数运行独立测试。不能仅凭校准集上的获益宣称测试性能改善。

### 第三轮：新增层 / 追加保护双阈值与消融

本轮不训练新网络，只改变发送端如何使用已有的任务收益分数。
对新增残差层使用 `lambda_add`，对追加局部保护副本使用 `lambda_protect`：

1. 分别过滤 `gain/extra_wire_bit <= lambda_family` 的动作（相等也拒绝）。
2. 从仍合格的动作中选原始每比特收益最大的动作，不用减阈值后的值重新排序。
3. 一类不合格时可继续执行另一类；每执行一次后重新计算两类候选，不永久禁用某类。
4. 两类都没有合格动作时才锁定该对象的 STOP。预算不足或没有合法动作则正常结束。

锚点、可靠清单、每单元基础层、RVQ 前缀和逐对象预算上限不变。
两阈值相等时复现原单阈值方法；均为零时复现不启用阈值的对照。
`lambda_protect=0` 表示不作正阈值过滤，**不是禁用保护**。
双阈值是决策门限，不是将排序分数校准成了真实任务损失。

先只研究已出现高预算退化的 `20 dB / IID loss=0`；这不是无信道错误，
仍有 Rayleigh 衰落导致的包擦除。不要把这个条件的结论外推至其他信道。
两轴先采用 `0,0.004,0.005,0.006`，包含旧选中值 0.004、零阈值轴和等阈值对角线。
16 个组合 × 5 预算 × 3 信道实现 = **240 项验证集评测**。
图文共享一组阈值，各预算也共享；仍用完整验证候选库，并检查训练/测试划分隔离。

```bash
cd /home/yuhualong/SSQA
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_protected_transmission.py \
  --calibrate-stop --separate-stop \
  --add-threshold-grid 0,0.004,0.005,0.006 \
  --protect-threshold-grid 0,0.004,0.005,0.006 \
  --bit-budgets 1024,1536,2048,2560,3072 \
  --snrs 20 --iid-losses 0 --realizations 3 \
  --resume --output artifacts/calibration/stop_calibration_actions.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_stop_actions_calibration_console.log
```

主方案和三个消融都在同一份验证结果中独立选优，使用相同约束与零阈值参照：
任何预算的平均 Rsum 降低超过 1 分即排除；跨预算平均 Rsum 距最优不超过
0.5 分时优先选实际发送比特较少的组合。图/文比特等权。候选全不合适时返回零阈值。

| 冻结测试策略 | 校准候选范围 |
|---|---|
| `predicted` | 两阈值为零 |
| `predicted_stop_shared` | 两阈值相等（单阈值对照） |
| `predicted_stop_add` | 保护阈值固定为零，只校准新增层阈值 |
| `predicted_stop_protect` | 新增层阈值固定为零，只校准保护阈值 |
| `predicted_stop_split` | 完整双阈值网格 |

JSON 的主方案在 `threshold_calibration.selected`，消融在
`threshold_calibration.ablations`，每个 `threshold` 是 `[add, protect]`。
`calibration_candidates.csv` 新增 `group/add_threshold/protect_threshold`，可对照主方案、
单阈值、两个单动作门限的候选与胜出者。若选中正阈值网格边界，先检查验证曲线
再决定是否扩展网格；不要直接根据测试表现改阈值。

新增 `fallback_add_actions` / `fallback_protect_actions`：原始最优动作被拒绝后，
实际转而执行新增层 / 追加保护的次数。可多次发生于同一对象，不能当成对象概率；
`summary.csv` 同时保存每对象平均次数。停止动作类型仍指未过滤的当前最优动作，
不是所有后续动作的反事实贡献。`stop_action_diagnostics.csv` 保留阶段直方图并加入
两类门限和转选次数。阈值不同的结果不再给出有歧义的单个 `stop_threshold`。

校准结束先检查结果，再运行测试；不自动启动测试或训练。若无需扩展网格：

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_protected_transmission.py \
  --stop-calibration artifacts/calibration/stop_calibration_actions.json \
  --policies predicted,predicted_stop_shared,predicted_stop_add,predicted_stop_protect,predicted_stop_split \
  --bit-budgets 1024,1536,2048,2560,3072 \
  --snrs 20 --iid-losses 0 --realizations 10 \
  --resume --resume-from artifacts/transmission/protected_rate_sweep.json \
  --output artifacts/transmission/protected_stop_actions_sweep.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_stop_actions_test_console.log
```

测试共 252 项，其中旧无 STOP 对照及两个参考点可复用 52 项，新计算 200 项。
输出自动包含双阈值相对无 STOP、单阈值和单动作消融的配对差值与区间。
比特、JSON/JSONL、CSV、曲线、控制台日志均保存；两条原命令均支持续跑。
不同策略可能选中相同阈值组合，这是合法的退化结果，不能强行宣称双阈值有优势。
本轮代码指纹已改变，旧 STOP 校准/测试文件保留作为历史结果，不能直接混入新校准
或当作新代码续跑；已审计的无 STOP 原始对照可按上述命令复用。

目前测试集已多次用于诊断设计，本轮结果仍属于迭代实验；正式论文的最终泛化确认
宜使用未参与设计决策的额外留出集，而非将当前测试集视为从未查看过的最终留出集。

### 第四轮：质量优先，只为明确的比特节省接受质量让步

选优规则版本为 `quality_first_material_savings_v2`。保持逐预算平均 Rsum
最多下降 1 分的验证约束，先从合格候选中找跨预算平均 Rsum 最高者。
质量完全相同时优先更少实际比特，再按阈值排序，保证选择可复现。
仅当另一个合格候选同时满足以下条件时，才允许它替代质量最优者：

- 平均 Rsum 相差不超过 `--stop-tie-tolerance`（默认 0.5 分）。
- 平均实际发送量相对质量最优者至少减少
  `--stop-min-bit-savings-fraction`（默认 0.01，即 1%）。

若有多个满足条件的候选，优先更少实际比特，再比较任务质量和阈值。
比特继续按预算、信道实现以及图/文模态等权汇总；节省比例的参照是同组的
质量最优候选，不是预算上限或零阈值。主方案和三个消融各自在自己的候选集合中
执行同样规则。1% 是本轮固定的工程取舍，不是数据证明的最优比例；它不保证测试集
每个预算都不退化。不要根据测试结果继续修改这个比例。

新增 `selection_details`，记录质量最优阈值、其得分和比特、允许接受质量让步
所需节省的比特量、实际质量差和节省量、最终选择理由。
`calibration_candidates.csv` 同时给出每个候选相对质量最优者的差值及门槛判定，
控制台为主方案和各消融打印选择依据。旧文件缺少新版本字段时仍按旧规则复算。

本轮只修改选择规则，可复用完整验证集的原始测量。无需训练或重跑 240 项信道评测：

```bash
cd /home/yuhualong/SSQA
set -o pipefail
python -u scripts/eval_protected_transmission.py \
  --reselect-stop-from artifacts/calibration/provenance/stop_calibration_actions_add_extended.json \
  --stop-min-bit-savings-fraction 0.01 \
  --stop-tie-tolerance 0.5 --stop-max-validation-drop 1.0 \
  --resume --output artifacts/calibration/stop_calibration_quality_first.json \
  2>&1 | tee -a artifacts/logs/calibration/global_anchor_v2_stop_quality_first_calibration_console.log
```

请使用生成原文件的 Conda 环境；离线重选不需要 GPU，也不会增加原来的 3 次
信道采样。它只接受完整校准结果，拒绝测试文件和未完成记录；核对原选择、原始
代码、模型文件、验证集与训练/测试划分。只允许已审计的选优/报告/入口变更，
任何调度、信道或模型计算代码变更都会阻止复用。新 JSON 保存原文件 SHA256、
原选优结果和测量代码指纹；原 JSON/日志不覆盖。

随后运行完整测试候选库，每个配置 10 次信道采样：

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_protected_transmission.py \
  --stop-calibration artifacts/calibration/stop_calibration_quality_first.json \
  --policies predicted,predicted_stop_shared,predicted_stop_split \
  --bit-budgets 1024,1536,2048,2560,3072 \
  --snrs 20 --iid-losses 0 --realizations 10 \
  --resume --resume-from artifacts/transmission/protected_rate_sweep.json \
  --output artifacts/transmission/protected_stop_quality_first_sweep.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_stop_quality_first_test_console.log
```

当前验证记录经新规则选出主方案 `[0.006, 0]`，单阈值对照 `[0.004, 0.004]`。
新增层单动作消融与主方案相同，保护单动作消融与无阈值对照相同，因此上述测试
只运行 3 个不同配置。共 152 项，其中原无 STOP 对照和参考点复用 52 项，新增 100 项。
该轮测试已完成：2048-bit 档相对无阈值的平均 Rsum 下降缩小至 0.270 分，
3072-bit 档提高 13.040 分。本结论仅对应 20 dB / IID loss=0，不能将阈值直接外推到其他信道。

### 其余三个信道条件的验证集校准

分别校准 10 dB / IID loss=0、10 dB / IID loss=0.3、20 dB / IID loss=0.3。
使用完整验证候选库，每个信道内图/文与五个预算共享一组阈值，继续使用质量优先、
至少 1% 比特节省才能接受 0.5 分平均质量让步、逐预算平均退化不超过 1 分的规则。
两类动作候选网格均为 `0,0.001,0.003,0.004,0.006`。
较小阈值来自之前的验证集诊断；全部测试集指标不参与这次选择。

直接使用现有入口，无需修改模型、调度和评测代码。以下两项按顺序运行，均不含
已完成的 20 dB / IID loss=0。第一项 750 个配置，第二项 375 个配置，共 1125 项。
每个输出分别保存阈值、消融选择、动作诊断、配对差值、JSON/JSONL、CSV、曲线和日志。

```bash
cd /home/yuhualong/SSQA
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_protected_transmission.py \
  --calibrate-stop --separate-stop \
  --add-threshold-grid 0,0.001,0.003,0.004,0.006 \
  --protect-threshold-grid 0,0.001,0.003,0.004,0.006 \
  --stop-min-bit-savings-fraction 0.01 \
  --stop-tie-tolerance 0.5 --stop-max-validation-drop 1.0 \
  --bit-budgets 1024,1536,2048,2560,3072 \
  --snrs 10 --iid-losses 0,0.3 --realizations 3 \
  --resume --output artifacts/calibration/stop_calibration_quality_snr10.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_stop_quality_snr10_console.log
```

第一项成功结束后运行：

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_protected_transmission.py \
  --calibrate-stop --separate-stop \
  --add-threshold-grid 0,0.001,0.003,0.004,0.006 \
  --protect-threshold-grid 0,0.001,0.003,0.004,0.006 \
  --stop-min-bit-savings-fraction 0.01 \
  --stop-tie-tolerance 0.5 --stop-max-validation-drop 1.0 \
  --bit-budgets 1024,1536,2048,2560,3072 \
  --snrs 20 --iid-losses 0.3 --realizations 3 \
  --resume --output artifacts/calibration/stop_calibration_quality_snr20_loss03.json \
  2>&1 | tee -a artifacts/logs/evaluation/global_anchor_v2_stop_quality_snr20_loss03_console.log
```

在之前的 Conda 环境中运行，两条原命令都支持续跑。这两份结果目前是待运行的
校准任务；运行结束后先检查完整性、退化约束、实际发送量及是否选中正阈值网格边界，
再决定冻结阈值做测试集评测。若返回 `[0,0]`，表示该信道在此候选范围内适合保持原分配，
不强制采用非零阈值。若选择边界并仍有上升趋势，应在验证集上补扫，再冻结参数。
