# 实验输出归档

2026-10-15 按用户批准的 A 清单整理。共归档 148 个文件，删除 141 个文件（59.64 MiB）。B 的 8 个历史原始 JSON 保留。

## 目录

| 目录 | 内容 |
|---|---|
| [logs/training](logs/training/) | 训练及标注生成控制台 |
| [logs/evaluation](logs/evaluation/) | 正式评测控制台 |
| [logs/calibration](logs/calibration/) | 当前校准及重选来源控制台 |
| [evaluations/encoder](evaluations/encoder/) | 编码器测试 |
| [evaluations/rvq](evaluations/rvq/) | 量化与层数消融 |
| [evaluations/importance](evaluations/importance/) | 标签级、完整批内与完整候选库评测 |
| [transmission](transmission/) | 正式多预算网格、四种信道的最新 STOP 测试、报告 |
| [calibration](calibration/) | 当前验证校准和报告 |
| [calibration/provenance](calibration/provenance/) | 质量优先重选必须保留的原始来源 |
| [history](history/) | 默认保留的旧 STOP 独有原始测量 |

## 当前干净数据实验（v3_clean）

- [实验记录：完成度、性能与日志勘误](../docs/pipeline_v3_clean.md#实验记录2026-11-12)
- [训练配置、结构化日志与标签清单](logs/pipeline_v3/structured/)
- [主网格原始结果](transmission/protected_rate_sweep_v3_clean.json)和[完整性报告](transmission/protected_rate_sweep_v3_clean_report/report_info.json)：1002/1002，未启用 STOP 或重传。

下方为清洗文本标记之前的历史结果，仅保留溯源，不作为当前性能依据。

## 历史结果与校准来源

| 条件 | 测试 | 校准来源 |
|---|---|---|
| 全网格 | [protected_rate_sweep.json](transmission/protected_rate_sweep.json) | 无 STOP，1002/1002 |
| 20 dB / 0% | [测试](transmission/protected_stop_quality_first_sweep.json) | [quality_first](calibration/stop_calibration_quality_first.json) |
| 10 dB / 0% | [测试](transmission/protected_stop_quality_snr10_loss0_sweep.json) | [loss0_upper](calibration/stop_calibration_quality_snr10_loss0_upper.json) |
| 10 dB / 30% | [测试](transmission/protected_stop_quality_snr10_loss03_sweep.json) | [snr10_extended](calibration/stop_calibration_quality_snr10_extended.json) |
| 20 dB / 30% | [测试](transmission/protected_stop_quality_snr20_loss03_sweep.json) | [snr20_loss03_extended](calibration/stop_calibration_quality_snr20_loss03_extended.json) |

## 路径和溯源

- [完整迁移索引](relocation_index.json)：原路径、新路径、SHA-256、删除依据和删除 JSON 的来源元数据。
- 原始 JSON/JSONL 和原报告内容保持逐字节不变；其中旧路径是历史来源信息，查询迁移索引可定位现文件。
- 统计表中的源路径也可能是归档前路径；不要为美化路径而改写原始结果，避免破坏校准指纹。
- [当前操作入口](../docs/task_utility_importance.md) 使用显式 --output/--stop-calibration/--resume-from；六个评测入口的默认值已统一到本目录；仅输出路径改动的精确指纹兼容登记见 configs/output_path_compatibility.json，未知计算变更仍被拒绝。
- 原始模型和训练结构化日志仍在对应 checkpoint 目录；importance_labels_v3/ 仍为训练标注目录。
- [清理执行记录](../docs/cleanup_completed_2026-10-15.md)。

最新默认值、输出文件及侧文件约定见 [输出路径说明](../docs/output_paths.md)。原始评测的源码指纹保留实验当时值；当前路径改动不改写这些原始记录。
