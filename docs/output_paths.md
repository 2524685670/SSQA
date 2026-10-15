# 项目输出路径约定

2026-10-15 已遍历所有训练、标注、评测、报告和说明生成入口，并同步到清理归档后的目录。

默认评测输出以**项目根目录**为基准，不受启动时工作目录影响。显式传入 `--output` / `--output-json` 仍尊重指定位置；需要评测其他检查点时，可用这些参数另设子目录，避免混用结果。

| 入口 | 默认输出（相对项目根目录） |
|---|---|
| `scripts/eval_head_ablation.py` | `artifacts/evaluations/encoder/test_retrieval.json` |
| `scripts/eval_rvq_simvq.py` | `artifacts/evaluations/rvq/test_stage_sweep.json` |
| `scripts/eval_counterfactual_importance.py` | `artifacts/evaluations/importance/importance_eval_v3.json` |
| `scripts/eval_importance_allocation.py` | `artifacts/evaluations/importance/allocation_eval_v3_full.json`；限制批数时为 `allocation_eval_v3_<N>batches.json` |
| `scripts/eval_importance_full_retrieval.py` | `artifacts/evaluations/importance/full_pool_retrieval_v3.json` |
| `scripts/eval_protected_transmission.py` 普通评测、无参数 `--report-only` | `artifacts/transmission/protected_rate_sweep.json` |
| 同上，`--calibrate-stop` | `artifacts/calibration/stop_calibration_fine.json` |
| 同上，`--calibrate-stop --separate-stop` | `artifacts/calibration/stop_calibration_actions.json` |
| 同上，`--reselect-stop-from` | `artifacts/calibration/stop_calibration_quality_first.json` |
| 同上，`--baselines-only` | `artifacts/transmission/quantized_baselines.json` |
| 同上，`--max-images` 小候选库检查 | 相应目录的 `smoke/` 子目录，避免使用完整候选库结果的默认位置 |

冻结 STOP 测试的默认文件名随校准来源匹配已有正式结果：

| `--stop-calibration` 文件名 | 默认测试结果（均在 `artifacts/transmission/`） |
|---|---|
| `stop_calibration_quality_first.json` | `protected_stop_quality_first_sweep.json` |
| `stop_calibration_quality_snr10_loss0_upper.json` | `protected_stop_quality_snr10_loss0_sweep.json` |
| `stop_calibration_quality_snr10_extended.json`，且 `--iid-losses 0.3` | `protected_stop_quality_snr10_loss03_sweep.json` |
| `stop_calibration_quality_snr20_loss03_extended.json` | `protected_stop_quality_snr20_loss03_sweep.json` |
| 其他校准文件 | 从校准文件名派生 `protected_stop..._sweep.json`，仍在上述传输目录 |

校准来源和信道必须相符，原来的划分、预算、模型、协议、阈值及源码校验继续执行。已有输出的覆盖、续跑规则保持原脚本行为。

## 附带文件

- 批内分配审计日志：结果旁的 `<stem>_batches.jsonl`；写入前会创建父目录，不再写进 `best/`。
- 完整候选库进度：结果旁的 `<stem>_progress.jsonl`。
- 传输/校准逐项日志与锁：结果旁的 `<stem>.jsonl`、`<stem>.lock`。
- 表格、图和动作诊断：结果旁的 `<stem>_report/`，包含 CSV、PNG、PDF、`report_info.json` 等。
- Python 控制台默认仍输出到终端，不额外创建控制台日志。需要保存时按操作文档使用 `tee -a artifacts/logs/...`；所有文档中的此类命令已同步，且应先 `mkdir -p` 创建日志父目录。

## 训练、标注与分享说明

| 输出入口 | 保持的输出位置 |
|---|---|
| `scripts/train.py`、`configs/train_config.py` | `clip_semantic_unit_ckpt_clean_v2/`：best/last、训练日志和摘要 |
| `scripts/train_rvq_simvq.py`、`configs/quant_config.py` | `rvq_simvq_ckpt_clean_v2/`：best/last、训练日志和摘要 |
| `scripts/train_counterfactual_importance.py`、对应 config | `importance_ckpt_v3/`：best/last、训练指标、日志和摘要 |
| `scripts/train_global_anchor.py` | `global_anchor_ckpt_v2/`：best/last、训练日志和运行配置 |
| `scripts/build_counterfactual_labels.py` | `importance_labels_v3/`：训练分片、manifest 和生成日志 |
| `utils/transmission_reporting.py` | 由调用方结果路径派生的相邻报告目录 |
| `docs/project_overview/generate_overview.py`、`render_and_check.cjs` | `docs/project_overview/`：说明文档、交互页、图表、PDF、预览及核查记录 |

以上训练相关目录已与上一次整理方案一致，保留现有检查点与标注的依赖路径；本次只统一评测默认输出和文档中的控制台日志位置。

## 源码指纹与续跑

路径默认值会改变评测脚本的 SHA-256，但没有改变编码、量化、调度、信道、评分、随机种子或阈值选择计算。

`configs/output_path_compatibility.json` 保存此次改动前后的完整精确指纹清单。兼容别名仅在当前 20 个受检源码与审计后的清单**全部一致**时启用；修改任何一个受检源码都会停止使用这些别名，未知计算变更依然拒绝复用。原先已审计的历史版本升级规则继续生效。

原始评测和校准 JSON/JSONL 不改写。通过新增的路径兼容检查，可继续使用归档的正式主网格、四份最新 STOP 测试和校准来源；质量优先规则的原始验证数据也可在校验后离线重选。

旧路径迁移查询见 [归档索引](../artifacts/relocation_index.json)，当前实验命令见 [操作文档](task_utility_importance.md)。
