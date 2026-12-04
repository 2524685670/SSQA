# SSQA 项目组件、功能与当前进展

> **2026-11-10 更正：本文所有数值与结论作废，待新流程重跑后替换。**
> 上游实验未剥离 Flickr30k-Entities 标注标记（`[/EN#<id>/<type> ...]`），
> 标记被送入 CLIP tokenizer，平均 token 长度 15.9 → 60.0，测试集
> 892/5000 条描述被截断；零样本 CLIP 的 Rsum 因此从 507.12 降到 431.58。
> 编码器、RVQ、重要度、全候选库检索与 1002 项主网格均受此影响。原始
> 结果与指纹保留不改。另：RVQ 码本现已改为冻结基的 SimVQ 参数化
> （`simvq_frozen_basis_v1`），旧检查点中的码本曾在训练中被直接更新。

核查日期：2026-10-15。依据当前代码、现行手册 `26-9-22.pdf`、训练日志和已保存评测。此次未重训或重跑大型评测。

## 给初次了解者的一分钟介绍

SSQA 研究的是：图像和文字经过带宽受限、会衰落和丢包的链路后，怎样仍能完成图文检索。它把内容压成离散的语义线索，让更有任务价值的信息优先获得比特和保护，接收端再用实际收到的信息找匹配的图或文字。

**当前已经完成带完整候选库实验的“语义编码—离散量化—重要度分配—保护传输—接收检索”仿真流程；跨模态纠错、纠错验收和回退协议尚未完成。** 当前应称为有实验支撑的研究仿真原型。

输入是图像或句子，发送端的分配还使用已知配对模态作上下文；输出是检索排序。现阶段没有验证脱离配对上下文的通用单模态发送，也不重建原始图片或文本。

![当前系统架构](architecture.svg)

## 组件与作用

| 组件 | 状态 | 对外说明 |
|---|---|---|
| 图文特征与语义单元 | 已训练 · 已测 | 从图片和句子中提取可比较的特征，再各聚合成 8 个语义单元。可理解为把内容整理成 8 份可单独传输的线索。 |
| 分层离散量化 | 已训练 · 已测 | 把连续向量变成短索引。先传粗略信息，有预算再补细节；接收端必须从第一层连续收到才能使用后续层。 |
| 任务重要度预测 V3 | 已训练 · 已测 | 学习判断下一份信息对“找对图或文字”有多大帮助，决定优先发什么。 |
| 全局锚点 V2 | 已训练 · 已测 | 给接收端一份整体内容摘要，补充局部线索；这份摘要也要压缩、计费并通过信道。 |
| 预算调度与不等保护 | 已实现 · 已测 | 在固定费用上限内，选择补充新细节还是给已有关键包多发副本。 |
| 信道与包状态 | 已实现 · 已测 | 模拟无线衰落和随机丢包，标记收到、丢失及因前缀断裂而无法解码的包。 |
| 接收重构与双向检索 | 已实现 · 已测 | 只用收到的索引还原整体和局部特征，在完整候选库里用图片找文字、用文字找图片。 |
| 验证集 STOP 策略 | 已校准 · 已测 | 当继续加细节或继续保护不值得时，停止可选动作，保留预算；也可以转去执行另一类有价值的动作。 |
| 有限包级重传 | 已有接口 · 主实验未启用 | 可对丢失的锚点或满足前序依赖的局部包补发一次。 |
| 实验管理与统计 | 已实现 · 已测 | 保存模型、数据和代码指纹，支持中断续跑、配对比较、置信区间及表图导出。 |
| 跨模态纠错与验收回退 | 手册规划 · 尚未接入 | 目标是利用收到的另一模态线索修复缺失或可疑索引，再判断修复是否值得接受，否则回退或请求重传。 |

## 做得怎么样：已有数据支持的结论

测试为 Flickr30K 自定义划分，1000 张独立图片、5000 条描述。图片找文字和文字找图片各计算 Recall@1/5/10；Rsum 是这六个百分数的和，范围 0–600，**不是正确率百分比**。以下是固定模型、固定测试集下 10 次独立信道实现的均值。

### 1. 相同预算下，重要度分配比均匀分配更有效

2048 bit/对象，均包含量化锚点、清单、包头、CRC 与重复保护；两策略实际平均发送量在该档均为 2048 bit。

| 信道 SNR / 额外 IID 丢包率 | 重要度+保护 Rsum | 均匀+保护 Rsum | 配对增益 [95% CI] | 相对均匀提升 | 图→文 R@1 / 文→图 R@1 |
|---|---:|---:|---|---:|---|
| 20 dB / 0% | 422.824 | 381.784 | +41.040 [39.541, 42.539] | +10.75% | 54.33% / 40.73% |
| 10 dB / 0% | 352.804 | 324.734 | +28.070 [25.316, 30.824] | +8.64% | 43.26% / 28.90% |
| 20 dB / 30% | 329.748 | 296.882 | +32.866 [30.948, 34.784] | +11.07% | 39.89% / 26.23% |
| 10 dB / 30% | 284.944 | 263.888 | +21.056 [18.512, 23.600] | +7.98% | 33.07% / 21.37% |

在已完成的 20 个预算/信道条件下，重要度+保护的平均 Rsum 均高于均匀、注意力和随机分配。这是这些对照内的结论，未做外部方法的同协议复现，不能据此宣称领域最优。

### 2. 重复保护在较差信道下确有作用

在 10 dB / 额外丢包 30% / 2048 bit 条件下，重要度+保护为 284.944，取消局部重复保护为 180.606，配对差 +104.338，95% CI [102.717, 105.959]。两者的全局锚点保护相同。20 dB / 额外丢包 0% 的对应差只有 +0.032，区间 [-0.077, 0.141]，不能声称每种信道都需要更多重复保护。

### 3. STOP 的收益依赖信道和预算，主要是动作取舍改善

以下统一看 3072 bit 上限；实际比特为每对象图/文均值等权平均，节省相对同条件无 STOP 的实际发送量计算。

| 信道 | 冻结阈值 [新增层, 保护] | 无 STOP → STOP Rsum | 配对差 [95% CI] | 实际平均 bit：无 STOP → STOP | 节省 |
|---|---|---|---|---|---:|
| 20 dB / 0% | [0.006, 0.0] | 414.224 → 427.264 | +13.040 [12.112, 13.968] | 3048.000 → 3047.896 | 0.003% |
| 10 dB / 0% | [0.01, 0.0] | 391.942 → 393.614 | +1.672 [0.319, 3.025] | 3048.000 → 2939.644 | 3.555% |
| 20 dB / 30% | [0.008, 0.001] | 369.822 → 373.316 | +3.494 [0.909, 6.079] | 3048.000 → 2900.752 | 4.831% |
| 10 dB / 30% | [0.006, 0.001] | 320.440 → 323.334 | +2.894 [1.494, 4.294] | 3048.000 → 2894.720 | 5.029% |

20 dB / 0% 时无 STOP 的高预算退化得到缓解，但 2048 bit 时 STOP 仍下降 0.270 Rsum。其 3072 bit 档节省约 0.003%，主要收益来自细节/保护动作的重新取舍，不能概括为“大幅省比特”。另外三种信道在 3072 bit 档约省 3.55%–5.03%。保护门限为 0 不表示禁用保护。

![四种信道下的质量与预算曲线](results.png)

### 4. 编码与量化已有效，但存在有损压缩代价

无信道语义编码器：全局分支 Rsum 431.58、局部单元 443.06、融合 473.52；融合相对全局提升 41.94（9.72%）。这是表示质量的消融结果，不是同预算链路收益。

局部量化的 unit-only Rsum 从 1 级 253.34 随前缀增加升至 8 级 412.22；未量化局部为 443.06，量化下降 30.84（6.96%）。早期保留干净全局特征的融合分数 450.42 只能作为 Oracle 诊断。当前完整量化、无信道参考为 429.66，两者均使用全部局部层，不能直接视作同预算信道对照。

V3 标签级联合下一动作：Top-1 35.12%，随机期望 8.43%；Top-3 命中 66.02%，随机期望 25.28%；预测动作收益 0.01027，随机 0.00223。这说明排序学到了信号，最终有效性仍以上面的完整检索结果为准。

## 当前做到哪一步

1. 已完成语义单元和任务头训练、局部 RVQ 训练、V3 反事实标注与重要度训练、V2 全局锚点训练。
2. 已完成按总线上比特预算的保护传输与完整候选库检索；主网格 1002/1002。
3. 四种信道的 STOP 验证校准与冻结测试均完成；文件内计数分别为 152/152、102/102、152/152、152/152（各文件包含复用记录，不能直接相加当独立实验量）。
4. 有限包级重传接口和单测存在，正式引用的网格关闭重传，未证明其系统收益。
5. 手册中的“跨模态候选索引修复→任务验收→拒绝回退→必要时重传”尚未接入；它是完整研究主线的主要待完成部分。

## 解读边界与下一阶段应验证的事项

- 当前仿真假设各副本独立衰落/丢包、CRC 理想检错、控制清单与反馈可靠且计费；没有真实无线链路、具体 FEC 比特编解码或突发相关丢包验证。时延是链路速率与 RTT 的估算，不是设备实测。
- 发送端已知配对模态作为重要度上下文，接收端评分只使用收到表示。部署需求若不允许发送端拥有配对上下文，需要另做实验。
- 当前主要证据来自单一数据集、固定训练检查点；置信区间只包含信道随机性，未包含训练种子或数据抽样差异；是逐点区间，未作多重比较校正。
- 测试集曾多次用于诊断设计，应使用新的独立留出集确认最终泛化；验证集阈值选择本身不能消除这一研究过程中的适应性。
- 当前单元具有集合结构，尚不能把单元直接解释为稳定的“人/车/动作”标签，也不能由 OT 对齐直接推断可恢复性。
- 建议下一里程碑：显式定位缺失 (模态, 单元, stage)，用另一模态生成候选索引，接入只依赖接收端可观测信息的验收/回退，最后与无修复、仅保护、仅重传做同预算消融。此为建议，没有修改研究路线或训练实现。

## 文档与实验来源

现行手册为 `26-9-22.pdf`。当前实验入口见 `docs/task_utility_importance.md` 顶部。2026-10-15 已按批准的 A 清理并归档，旧路径可通过 `artifacts/relocation_index.json` 查询；历史步骤中的进度描述不代表当前状态。V1 的历史评分曾被修正，此处不使用旧 V1 数值比较性能。

原多预算网格的部分调度/报告源码指纹早于当前代码；最新四份 STOP 结果显式记录历史无 STOP 对照的复用来源。当前评测入口已统一输出路径，因此部分源码指纹与原实验不同；本次仅路径改动已通过精确指纹登记兼容，未知计算变化仍拒绝复用。报告核对了复用对照均值及其区间，并核验四个模型文件 SHA-256。这里是历史实验审阅，未重算全部信道样本。

### 图文特征与语义单元

CLIP ViT-B/32 冻结；使用倒数第二层 token；内容驱动的共享集合聚合器，配合检索、多样性、协方差和 OT 对齐约束。单元编号不是固定的物体类别。

代码或设计依据：[models/semantic_unit_encoder.py](../../models/semantic_unit_encoder.py)、[modules/clip_backbone.py](../../modules/clip_backbone.py)、[modules/semantic_aggregator.py](../../modules/semantic_aggregator.py)、[modules/losses.py](../../modules/losses.py)

### 分层离散量化

局部 RVQ-SimVQ：每单元 8 级、每级 256 码字，即 8 bit/级。完整局部有效载荷为 8×8×8=512 bit/对象，尚未包含包头、CRC、锚点和保护。

代码或设计依据：[modules/rvq_simvq.py](../../modules/rvq_simvq.py)、[scripts/train_rvq_simvq.py](../../scripts/train_rvq_simvq.py)、[scripts/eval_rvq_simvq.py](../../scripts/eval_rvq_simvq.py)

### 任务重要度预测 V3

以冻结接收端的反事实任务收益训练，结合本模态、配对模态、当前重构和下一层候选，联合排序图文合法动作；输出是任务效用的排序代理，不能直接当成真实损失或恢复概率。

代码或设计依据：[modules/counterfactual_importance.py](../../modules/counterfactual_importance.py)、[scripts/build_counterfactual_labels.py](../../scripts/build_counterfactual_labels.py)、[scripts/train_counterfactual_importance.py](../../scripts/train_counterfactual_importance.py)

### 全局锚点 V2

完整 16 级锚点打为一个包，128 bit 索引 + 16 bit 包头 + 16 bit CRC，独立发送 3 份共 480 bit。主实验没有免费的干净全局特征旁路。

代码或设计依据：[scripts/train_global_anchor.py](../../scripts/train_global_anchor.py)、[modules/packet_protection.py](../../modules/packet_protection.py)

### 预算调度与不等保护

确定性贪心调度以期望代理收益/新增线上比特选择动作，并计算基础层对后续层的依赖。保护为 1/2/3 份真实副本；每份独立过信道并计费。不是已实现的 LDPC/Polar 编码。

代码或设计依据：[modules/packet_protection.py](../../modules/packet_protection.py)

### 信道与包状态

支持无损、IID 擦除和块 Rayleigh 信道；主实验组合独立副本衰落与额外 IID 丢包，CRC 理想检错。清单与反馈采用已计费可靠控制信道假设。

代码或设计依据：[channels/base_channel.py](../../channels/base_channel.py)、[channels/rayleigh_packet_channel.py](../../channels/rayleigh_packet_channel.py)、[channels/packet_erasure_channel.py](../../channels/packet_erasure_channel.py)、[channels/identity_channel.py](../../channels/identity_channel.py)、[modules/packet_protection.py](../../modules/packet_protection.py)

### 接收重构与双向检索

全局归一化余弦分数与局部 Sinkhorn OT 匹配分数融合；当前权重约为 37.9% / 62.1%。输出是检索排序，不生成原始图片或句子。

代码或设计依据：[receiver/retrieval_receiver.py](../../receiver/retrieval_receiver.py)、[modules/retrieval_head.py](../../modules/retrieval_head.py)、[modules/ot_matching.py](../../modules/ot_matching.py)、[scripts/eval_importance_full_retrieval.py](../../scripts/eval_importance_full_retrieval.py)

### 验证集 STOP 策略

新增层与追加保护各有门限，按信道在验证集选定后冻结到测试集。四种信道的最新测试均完成。它控制发送决策，不是纠错后的任务验收。

代码或设计依据：[utils/stop_calibration.py](../../utils/stop_calibration.py)、[modules/packet_protection.py](../../modules/packet_protection.py)、[scripts/eval_protected_transmission.py](../../scripts/eval_protected_transmission.py)

### 有限包级重传

额外重传预算与 32 bit NACK 分别计费；有相关单测。当前引用的多预算正式结果 max_retransmissions=0，不能据此宣称重传收益，更不是任务验收驱动的重传闭环。

代码或设计依据：[modules/packet_protection.py](../../modules/packet_protection.py)、[tests/test_packet_protection.py](../../tests/test_packet_protection.py)

### 实验管理与统计

固定测试集 1000 图/5000 文本。主网格 5 预算×4 信道×5 策略×10 实现=1000 组，加 2 个非同预算无信道参考，共 1002/1002。

代码或设计依据：[utils/checkpoints.py](../../utils/checkpoints.py)、[utils/transmission_reporting.py](../../utils/transmission_reporting.py)、[scripts/eval_protected_transmission.py](../../scripts/eval_protected_transmission.py)、[tests/test_transmission_reporting.py](../../tests/test_transmission_reporting.py)

### 跨模态纠错与验收回退

当前未发现候选索引搜索、修复触发、任务验收、接受/拒绝回退构成的端到端纠错流程。已有跨模态恢复代理和 OT 匹配不等于已完成纠错。

代码或设计依据：[26-9-22.pdf](../../26-9-22.pdf)、[modules/counterfactual_importance.py](../../modules/counterfactual_importance.py)

### 数字来源

- [encoder：artifacts/evaluations/encoder/test_retrieval.json](../../artifacts/evaluations/encoder/test_retrieval.json)；SHA-256 `4ba72455f5e9462cb88361cbac72be312e8aca1481067d3f368532ef86dff85e`。
- [rvq：artifacts/evaluations/rvq/test_stage_sweep.json](../../artifacts/evaluations/rvq/test_stage_sweep.json)；SHA-256 `8adb355753b109219d3417855e0620ccdadf2a487870ee8898b52c0b5a450e2a`。
- [importance：artifacts/evaluations/importance/importance_eval_v3.json](../../artifacts/evaluations/importance/importance_eval_v3.json)；SHA-256 `9521afbf543c5795de4c39ed8b0b7ab1fd21c1e24850feb3f3786ffaaa4d8511`。
- [allocation：artifacts/evaluations/importance/full_pool_retrieval_v3.json](../../artifacts/evaluations/importance/full_pool_retrieval_v3.json)；SHA-256 `f79552d4e56938f62475a7a23312e952209764ee16c7649c601352600d77ca21`。
- [rate：artifacts/transmission/protected_rate_sweep.json](../../artifacts/transmission/protected_rate_sweep.json)；SHA-256 `c4d4df3d57030612afd647c8a6e703d9f57d6239f5b28951b444c2304283638d`。
- [20/0：artifacts/transmission/protected_stop_quality_first_sweep.json](../../artifacts/transmission/protected_stop_quality_first_sweep.json)；SHA-256 `53f4d5fd0a9955de6fb47cf8b8067f928435f9a417438ad8d7dd33c04f97a003`。
- [10/0：artifacts/transmission/protected_stop_quality_snr10_loss0_sweep.json](../../artifacts/transmission/protected_stop_quality_snr10_loss0_sweep.json)；SHA-256 `2ae56f8e8f265746d224ea2b3f28478fd360dbed8610a7e3ca71e32c307b1b8e`。
- [10/0.3：artifacts/transmission/protected_stop_quality_snr10_loss03_sweep.json](../../artifacts/transmission/protected_stop_quality_snr10_loss03_sweep.json)；SHA-256 `52e97291864d084a1337058fd5dc8ffe49a75354ddcfd2724a15525235f6ee47`。
- [20/0.3：artifacts/transmission/protected_stop_quality_snr20_loss03_sweep.json](../../artifacts/transmission/protected_stop_quality_snr20_loss03_sweep.json)；SHA-256 `679043acafb317f4a528baf4322db9a0eb5db50dad3187ad8fffed4edd36a65f`。

完整提取数据与核验状态见 [evidence.json](evidence.json)。交互说明见 [index.html](index.html)。

默认输出与源码兼容说明见 [output_paths.md](../output_paths.md)。测试和浏览器核查见 [verification.json](verification.json)。
