# 项目输出清理与归档审批清单

**状态：用户已批准 A 并整理，现已执行完成。B 未批准删除，8 个原始 JSON 已归档保留。**

执行结果见 [cleanup_completed_2026-10-15.md](cleanup_completed_2026-10-15.md)。下文保留审批时的原路径快照，已删除文件的旧链接不再指向现存文件。

核查日期：2026-10-15；项目根目录：`/home/yuhualong/SSQA`。以下表中路径相对该根目录。

建议 A：删除 141 个文件，约 59.64 MiB。可选 B：再删除 8 个历史原始 JSON，约 28.18 MiB。按 A 整理归档 148 个文件；若同时批准 B，则归档 140 个文件。

主目录现有 33 个日志：拟删 12 个、归档 21 个，批准整理后根目录不再散放这些日志。

## 判定依据与需要保留的证据

- V1 评测存在已知全局评分归一化口径问题；旧分数不用于正式比较。V1 检查点是 V2 初始化来源，保留模型。
- V2 初轮的 62/62 条结果与正式 1002 条中的对应记录逐条完全相同；重复文件可删，正式网格保留。
- 早期 25 批分配日志是完整 125 批日志的逐行相同前缀，best/ 下另有一份相同副本。
- 旧 STOP 历史 JSON 有独有测量，不能因为分数低就判为无效。默认 A 保留这些 JSON 并归档，仅删除重复日志与过期派生图表。
- 旧 STOP JSONL 已全部逐条核对与各自 JSON.results 一致。
- `stop_calibration_actions_add_extended.json` 是当前 quality_first 重选的原始来源，其 SHA 与重选 input_sha256 一致，必须保留；其旧派生图表可以删除。
- 当前正式主网格、四份最新 STOP 测试、四份直接采用的校准来源，以及质量优先重选原始来源全部保留。
- 约 13 GiB 的 importance_labels_v3 是训练标注数据而非日志，本轮不列为删除项。

## A：建议删除的逐文件清单

每一行是单个具体文件；不使用通配符删目录。表中“覆盖来源”若属于 B，则默认保留；批准 B 等于同时放弃这一历史原始记录。

### V1旧口径评测

| 编号 | 文件 | 大小 | 删除原因 |
|---|---|---:|---|
| A001 | [global_anchor_ckpt_v1/protected_smoke.json](../global_anchor_ckpt_v1/protected_smoke.json) | 0.01 MiB | V1 旧评测采用了后来修正的全局评分归一化口径，不能用于当前正式性能比较；其中 smoke 还是小样本接口测试。保留 V1 模型和训练记录。 |
| A002 | [global_anchor_ckpt_v1/protected_smoke.jsonl](../global_anchor_ckpt_v1/protected_smoke.jsonl) | 0.00 MiB | V1 旧评测采用了后来修正的全局评分归一化口径，不能用于当前正式性能比较；其中 smoke 还是小样本接口测试。保留 V1 模型和训练记录。 |
| A003 | [global_anchor_ckpt_v1/protected_full_pool.json](../global_anchor_ckpt_v1/protected_full_pool.json) | 0.02 MiB | V1 旧评测采用了后来修正的全局评分归一化口径，不能用于当前正式性能比较；其中 smoke 还是小样本接口测试。保留 V1 模型和训练记录。 |
| A004 | [global_anchor_ckpt_v1/protected_full_pool.jsonl](../global_anchor_ckpt_v1/protected_full_pool.jsonl) | 0.01 MiB | V1 旧评测采用了后来修正的全局评分归一化口径，不能用于当前正式性能比较；其中 smoke 还是小样本接口测试。保留 V1 模型和训练记录。 |

### V1旧口径控制台

| 编号 | 文件 | 大小 | 删除原因 |
|---|---|---:|---|
| A005 | [global_anchor_eval_console.log](../global_anchor_eval_console.log) | 0.19 MiB | 对应 V1 旧口径或小样本 smoke 评测，当前正式结果不采用这些分数。 |
| A006 | [global_anchor_smoke_console.log](../global_anchor_smoke_console.log) | 0.12 MiB | 对应 V1 旧口径或小样本 smoke 评测，当前正式结果不采用这些分数。 |

### V2已覆盖初轮结果

| 编号 | 文件 | 大小 | 删除原因 |
|---|---|---:|---|
| A007 | [global_anchor_ckpt_v2/protected_full_pool.json](../global_anchor_ckpt_v2/protected_full_pool.json) | 0.19 MiB | 初轮 3 次信道实现结果的 62/62 条记录已逐条确认完整包含于正式 protected_rate_sweep.json；保留正式 1002 条结果及其 reused_from 元数据。删除后不再保有初轮独立源文件，数值记录仍在正式结果中。 |
| A008 | [global_anchor_ckpt_v2/protected_full_pool.jsonl](../global_anchor_ckpt_v2/protected_full_pool.jsonl) | 0.12 MiB | 初轮 3 次信道实现结果的 62/62 条记录已逐条确认完整包含于正式 protected_rate_sweep.json；保留正式 1002 条结果及其 reused_from 元数据。删除后不再保有初轮独立源文件，数值记录仍在正式结果中。 |
| A009 | [global_anchor_v2_eval_console.log](../global_anchor_v2_eval_console.log) | 0.74 MiB | 初轮 3 次信道实现结果的 62/62 条记录已逐条确认完整包含于正式 protected_rate_sweep.json；保留正式 1002 条结果及其 reused_from 元数据。删除后不再保有初轮独立源文件，数值记录仍在正式结果中。 |

### 已覆盖小规模分配检查

| 编号 | 文件 | 大小 | 删除原因 |
|---|---|---:|---|
| A010 | [importance_ckpt_v3/allocation_eval_v3.json](../importance_ckpt_v3/allocation_eval_v3.json) | 0.00 MiB | 早期 25 批/1000 行批内分配检查；其 26 行审计日志（含起始记录）是完整 125 批日志的逐行相同前缀。保留完整批内评测和完整候选库评测；best 目录内该日志也与小样本日志完全相同。 |
| A011 | [importance_ckpt_v3/allocation_eval_v3_batches.jsonl](../importance_ckpt_v3/allocation_eval_v3_batches.jsonl) | 0.07 MiB | 早期 25 批/1000 行批内分配检查；其 26 行审计日志（含起始记录）是完整 125 批日志的逐行相同前缀。保留完整批内评测和完整候选库评测；best 目录内该日志也与小样本日志完全相同。 |
| A012 | [importance_ckpt_v3/best/allocation_eval_log.jsonl](../importance_ckpt_v3/best/allocation_eval_log.jsonl) | 0.07 MiB | 早期 25 批/1000 行批内分配检查；其 26 行审计日志（含起始记录）是完整 125 批日志的逐行相同前缀。保留完整批内评测和完整候选库评测；best 目录内该日志也与小样本日志完全相同。 |
| A013 | [importance_v3_allocation_console.log](../importance_v3_allocation_console.log) | 0.12 MiB | 早期 25 批/1000 行批内分配检查；其 26 行审计日志（含起始记录）是完整 125 批日志的逐行相同前缀。保留完整批内评测和完整候选库评测；best 目录内该日志也与小样本日志完全相同。 |

### 旧研究重复JSONL

| 编号 | 文件 | 大小 | 删除原因 |
|---|---|---:|---|
| A014 | [global_anchor_ckpt_v2/stop_calibration.jsonl](../global_anchor_ckpt_v2/stop_calibration.jsonl) | 0.91 MiB | 逐条验证 JSONL 全部内容已包含于同名 JSON 的 results，且行数一致。默认保留原始 JSON；此重复逐项日志可删除。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A024 | [global_anchor_ckpt_v2/stop_calibration_fine.jsonl](../global_anchor_ckpt_v2/stop_calibration_fine.jsonl) | 2.16 MiB | 逐条验证 JSONL 全部内容已包含于同名 JSON 的 results，且行数一致。默认保留原始 JSON；此重复逐项日志可删除。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A036 | [global_anchor_ckpt_v2/stop_calibration_actions.jsonl](../global_anchor_ckpt_v2/stop_calibration_actions.jsonl) | 1.01 MiB | 逐条验证 JSONL 全部内容已包含于同名 JSON 的 results，且行数一致。默认保留原始 JSON；此重复逐项日志可删除。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A048 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10.jsonl](../global_anchor_ckpt_v2/stop_calibration_quality_snr10.jsonl) | 3.19 MiB | 逐条验证 JSONL 全部内容已包含于同名 JSON 的 results，且行数一致。默认保留原始 JSON；此重复逐项日志可删除。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A060 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03.jsonl](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03.jsonl) | 1.59 MiB | 逐条验证 JSONL 全部内容已包含于同名 JSON 的 results，且行数一致。默认保留原始 JSON；此重复逐项日志可删除。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A072 | [global_anchor_ckpt_v2/protected_stop_sweep.jsonl](../global_anchor_ckpt_v2/protected_stop_sweep.jsonl) | 2.58 MiB | 逐条验证 JSONL 全部内容已包含于同名 JSON 的 results，且行数一致。默认保留原始 JSON；此重复逐项日志可删除。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A082 | [global_anchor_ckpt_v2/protected_stop_fine_sweep.jsonl](../global_anchor_ckpt_v2/protected_stop_fine_sweep.jsonl) | 0.30 MiB | 逐条验证 JSONL 全部内容已包含于同名 JSON 的 results，且行数一致。默认保留原始 JSON；此重复逐项日志可删除。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A093 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep.jsonl](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep.jsonl) | 0.53 MiB | 逐条验证 JSONL 全部内容已包含于同名 JSON 的 results，且行数一致。默认保留原始 JSON；此重复逐项日志可删除。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |

### 旧研究派生报告

| 编号 | 文件 | 大小 | 删除原因 |
|---|---|---:|---|
| A015 | [global_anchor_ckpt_v2/stop_calibration_report/paired_differences.csv](../global_anchor_ckpt_v2/stop_calibration_report/paired_differences.csv) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A016 | [global_anchor_ckpt_v2/stop_calibration_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_report/rate_i2t_R1.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A017 | [global_anchor_ckpt_v2/stop_calibration_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/stop_calibration_report/rate_i2t_R1.png) | 0.20 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A018 | [global_anchor_ckpt_v2/stop_calibration_report/rate_rsum.pdf](../global_anchor_ckpt_v2/stop_calibration_report/rate_rsum.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A019 | [global_anchor_ckpt_v2/stop_calibration_report/rate_rsum.png](../global_anchor_ckpt_v2/stop_calibration_report/rate_rsum.png) | 0.21 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A020 | [global_anchor_ckpt_v2/stop_calibration_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_report/rate_t2i_R1.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A021 | [global_anchor_ckpt_v2/stop_calibration_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/stop_calibration_report/rate_t2i_R1.png) | 0.19 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A022 | [global_anchor_ckpt_v2/stop_calibration_report/report_info.json](../global_anchor_ckpt_v2/stop_calibration_report/report_info.json) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A023 | [global_anchor_ckpt_v2/stop_calibration_report/summary.csv](../global_anchor_ckpt_v2/stop_calibration_report/summary.csv) | 0.45 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A025 | [global_anchor_ckpt_v2/stop_calibration_fine_report/calibration_candidates.csv](../global_anchor_ckpt_v2/stop_calibration_fine_report/calibration_candidates.csv) | 0.02 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A026 | [global_anchor_ckpt_v2/stop_calibration_fine_report/paired_differences.csv](../global_anchor_ckpt_v2/stop_calibration_fine_report/paired_differences.csv) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A027 | [global_anchor_ckpt_v2/stop_calibration_fine_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_fine_report/rate_i2t_R1.pdf) | 0.04 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A028 | [global_anchor_ckpt_v2/stop_calibration_fine_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/stop_calibration_fine_report/rate_i2t_R1.png) | 0.27 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A029 | [global_anchor_ckpt_v2/stop_calibration_fine_report/rate_rsum.pdf](../global_anchor_ckpt_v2/stop_calibration_fine_report/rate_rsum.pdf) | 0.04 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A030 | [global_anchor_ckpt_v2/stop_calibration_fine_report/rate_rsum.png](../global_anchor_ckpt_v2/stop_calibration_fine_report/rate_rsum.png) | 0.30 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A031 | [global_anchor_ckpt_v2/stop_calibration_fine_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_fine_report/rate_t2i_R1.pdf) | 0.04 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A032 | [global_anchor_ckpt_v2/stop_calibration_fine_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/stop_calibration_fine_report/rate_t2i_R1.png) | 0.28 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A033 | [global_anchor_ckpt_v2/stop_calibration_fine_report/report_info.json](../global_anchor_ckpt_v2/stop_calibration_fine_report/report_info.json) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A034 | [global_anchor_ckpt_v2/stop_calibration_fine_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/stop_calibration_fine_report/stop_action_diagnostics.csv) | 0.25 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A035 | [global_anchor_ckpt_v2/stop_calibration_fine_report/summary.csv](../global_anchor_ckpt_v2/stop_calibration_fine_report/summary.csv) | 0.83 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A037 | [global_anchor_ckpt_v2/stop_calibration_actions_report/calibration_candidates.csv](../global_anchor_ckpt_v2/stop_calibration_actions_report/calibration_candidates.csv) | 0.02 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A038 | [global_anchor_ckpt_v2/stop_calibration_actions_report/paired_differences.csv](../global_anchor_ckpt_v2/stop_calibration_actions_report/paired_differences.csv) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A039 | [global_anchor_ckpt_v2/stop_calibration_actions_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_actions_report/rate_i2t_R1.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A040 | [global_anchor_ckpt_v2/stop_calibration_actions_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/stop_calibration_actions_report/rate_i2t_R1.png) | 0.11 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A041 | [global_anchor_ckpt_v2/stop_calibration_actions_report/rate_rsum.pdf](../global_anchor_ckpt_v2/stop_calibration_actions_report/rate_rsum.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A042 | [global_anchor_ckpt_v2/stop_calibration_actions_report/rate_rsum.png](../global_anchor_ckpt_v2/stop_calibration_actions_report/rate_rsum.png) | 0.10 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A043 | [global_anchor_ckpt_v2/stop_calibration_actions_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_actions_report/rate_t2i_R1.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A044 | [global_anchor_ckpt_v2/stop_calibration_actions_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/stop_calibration_actions_report/rate_t2i_R1.png) | 0.10 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A045 | [global_anchor_ckpt_v2/stop_calibration_actions_report/report_info.json](../global_anchor_ckpt_v2/stop_calibration_actions_report/report_info.json) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A046 | [global_anchor_ckpt_v2/stop_calibration_actions_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/stop_calibration_actions_report/stop_action_diagnostics.csv) | 0.11 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A047 | [global_anchor_ckpt_v2/stop_calibration_actions_report/summary.csv](../global_anchor_ckpt_v2/stop_calibration_actions_report/summary.csv) | 0.45 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A049 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/calibration_candidates.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/calibration_candidates.csv) | 0.07 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A050 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/paired_differences.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/paired_differences.csv) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A051 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_i2t_R1.pdf) | 0.04 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A052 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_i2t_R1.png) | 0.20 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A053 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_rsum.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_rsum.pdf) | 0.04 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A054 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_rsum.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_rsum.png) | 0.19 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A055 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_t2i_R1.pdf) | 0.04 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A056 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/rate_t2i_R1.png) | 0.18 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A057 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/report_info.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/report_info.json) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A058 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/stop_action_diagnostics.csv) | 0.33 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A059 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/summary.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_report/summary.csv) | 1.43 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A061 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/calibration_candidates.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/calibration_candidates.csv) | 0.04 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A062 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/paired_differences.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/paired_differences.csv) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A063 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_i2t_R1.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A064 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_i2t_R1.png) | 0.14 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A065 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_rsum.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_rsum.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A066 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_rsum.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_rsum.png) | 0.14 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A067 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_t2i_R1.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A068 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/rate_t2i_R1.png) | 0.13 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A069 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/report_info.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/report_info.json) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A070 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/stop_action_diagnostics.csv) | 0.16 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A071 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/summary.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_report/summary.csv) | 0.71 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |
| A073 | [global_anchor_ckpt_v2/protected_stop_sweep_report/paired_differences.csv](../global_anchor_ckpt_v2/protected_stop_sweep_report/paired_differences.csv) | 0.68 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A074 | [global_anchor_ckpt_v2/protected_stop_sweep_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/protected_stop_sweep_report/rate_i2t_R1.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A075 | [global_anchor_ckpt_v2/protected_stop_sweep_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/protected_stop_sweep_report/rate_i2t_R1.png) | 0.27 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A076 | [global_anchor_ckpt_v2/protected_stop_sweep_report/rate_rsum.pdf](../global_anchor_ckpt_v2/protected_stop_sweep_report/rate_rsum.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A077 | [global_anchor_ckpt_v2/protected_stop_sweep_report/rate_rsum.png](../global_anchor_ckpt_v2/protected_stop_sweep_report/rate_rsum.png) | 0.28 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A078 | [global_anchor_ckpt_v2/protected_stop_sweep_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/protected_stop_sweep_report/rate_t2i_R1.pdf) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A079 | [global_anchor_ckpt_v2/protected_stop_sweep_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/protected_stop_sweep_report/rate_t2i_R1.png) | 0.26 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A080 | [global_anchor_ckpt_v2/protected_stop_sweep_report/report_info.json](../global_anchor_ckpt_v2/protected_stop_sweep_report/report_info.json) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A081 | [global_anchor_ckpt_v2/protected_stop_sweep_report/summary.csv](../global_anchor_ckpt_v2/protected_stop_sweep_report/summary.csv) | 0.38 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A083 | [global_anchor_ckpt_v2/protected_stop_fine_sweep_report/paired_differences.csv](../global_anchor_ckpt_v2/protected_stop_fine_sweep_report/paired_differences.csv) | 0.03 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A084 | [global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_i2t_R1.pdf) | 0.02 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A085 | [global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_i2t_R1.png) | 0.08 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A086 | [global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_rsum.pdf](../global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_rsum.pdf) | 0.02 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A087 | [global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_rsum.png](../global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_rsum.png) | 0.08 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A088 | [global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_t2i_R1.pdf) | 0.02 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A089 | [global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/protected_stop_fine_sweep_report/rate_t2i_R1.png) | 0.07 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A090 | [global_anchor_ckpt_v2/protected_stop_fine_sweep_report/report_info.json](../global_anchor_ckpt_v2/protected_stop_fine_sweep_report/report_info.json) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A091 | [global_anchor_ckpt_v2/protected_stop_fine_sweep_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/protected_stop_fine_sweep_report/stop_action_diagnostics.csv) | 0.02 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A092 | [global_anchor_ckpt_v2/protected_stop_fine_sweep_report/summary.csv](../global_anchor_ckpt_v2/protected_stop_fine_sweep_report/summary.csv) | 0.04 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A094 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/paired_differences.csv](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/paired_differences.csv) | 0.09 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |
| A095 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_i2t_R1.pdf) | 0.02 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |
| A096 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_i2t_R1.png) | 0.09 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |
| A097 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_rsum.pdf](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_rsum.pdf) | 0.02 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |
| A098 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_rsum.png](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_rsum.png) | 0.08 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |
| A099 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_t2i_R1.pdf) | 0.02 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |
| A100 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/rate_t2i_R1.png) | 0.08 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |
| A101 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/report_info.json](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/report_info.json) | 0.00 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |
| A102 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/stop_action_diagnostics.csv) | 0.05 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |
| A103 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/summary.csv](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep_report/summary.csv) | 0.07 MiB | 旧研究的派生图表/统计表，不用于当前正式结论；默认保留同名原始 JSON。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |

### 重选来源重复JSONL

| 编号 | 文件 | 大小 | 删除原因 |
|---|---|---:|---|
| A104 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended.jsonl](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended.jsonl) | 1.02 MiB | 与同名源 JSON 的 240 条 results 完全重复；源 JSON 必须保留用于核验质量优先重选的 input_sha256。 |

### 旧选优规则派生报告

| 编号 | 文件 | 大小 | 删除原因 |
|---|---|---:|---|
| A105 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/calibration_candidates.csv](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/calibration_candidates.csv) | 0.02 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |
| A106 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/paired_differences.csv](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/paired_differences.csv) | 0.00 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |
| A107 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_i2t_R1.pdf) | 0.03 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |
| A108 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_i2t_R1.png) | 0.13 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |
| A109 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_rsum.pdf](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_rsum.pdf) | 0.03 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |
| A110 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_rsum.png](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_rsum.png) | 0.12 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |
| A111 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_t2i_R1.pdf) | 0.03 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |
| A112 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/rate_t2i_R1.png) | 0.12 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |
| A113 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/report_info.json](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/report_info.json) | 0.00 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |
| A114 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/stop_action_diagnostics.csv) | 0.11 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |
| A115 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/summary.csv](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended_report/summary.csv) | 0.45 MiB | 旧选优规则的派生报告；相同 240 项原始验证测量已在 quality_first 中按当前规则重新选优和生成正式报告。保留原始来源 JSON 和重选记录。 |

### 旧研究控制台

| 编号 | 文件 | 大小 | 删除原因 |
|---|---|---:|---|
| A116 | [global_anchor_v2_stop_calibration_console.log](../global_anchor_v2_stop_calibration_console.log) | 3.00 MiB | 旧轮次控制台进度与摘要，不用于当前正式结论；对应原始 JSON 默认归档保留。早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 |
| A117 | [global_anchor_v2_stop_eval_console.log](../global_anchor_v2_stop_eval_console.log) | 2.52 MiB | 旧轮次控制台进度与摘要，不用于当前正式结论；对应原始 JSON 默认归档保留。早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 |
| A118 | [global_anchor_v2_stop_fine_console.log](../global_anchor_v2_stop_fine_console.log) | 6.63 MiB | 旧轮次控制台进度与摘要，不用于当前正式结论；对应原始 JSON 默认归档保留。第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 |
| A119 | [global_anchor_v2_stop_fine_test_console.log](../global_anchor_v2_stop_fine_test_console.log) | 0.77 MiB | 旧轮次控制台进度与摘要，不用于当前正式结论；对应原始 JSON 默认归档保留。单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 |
| A120 | [global_anchor_v2_stop_actions_calibration_console.log](../global_anchor_v2_stop_actions_calibration_console.log) | 3.25 MiB | 旧轮次控制台进度与摘要，不用于当前正式结论；对应原始 JSON 默认归档保留。20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 |
| A121 | [global_anchor_v2_stop_actions_add_extended_test_console.log](../global_anchor_v2_stop_actions_add_extended_test_console.log) | 1.60 MiB | 旧轮次控制台进度与摘要，不用于当前正式结论；对应原始 JSON 默认归档保留。旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 |
| A122 | [global_anchor_v2_stop_quality_snr10_console.log](../global_anchor_v2_stop_quality_snr10_console.log) | 9.89 MiB | 旧轮次控制台进度与摘要，不用于当前正式结论；对应原始 JSON 默认归档保留。10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 |
| A123 | [global_anchor_v2_stop_quality_snr20_loss03_console.log](../global_anchor_v2_stop_quality_snr20_loss03_console.log) | 5.00 MiB | 旧轮次控制台进度与摘要，不用于当前正式结论；对应原始 JSON 默认归档保留。20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 |

### 空闲锁文件

| 编号 | 文件 | 大小 | 删除原因 |
|---|---|---:|---|
| A124 | [global_anchor_ckpt_v2/protected_rate_sweep.lock](../global_anchor_ckpt_v2/protected_rate_sweep.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A125 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep.lock](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A126 | [global_anchor_ckpt_v2/protected_stop_fine_sweep.lock](../global_anchor_ckpt_v2/protected_stop_fine_sweep.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A127 | [global_anchor_ckpt_v2/protected_stop_quality_first_sweep.lock](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A128 | [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep.lock](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A129 | [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep.lock](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A130 | [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep.lock](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A131 | [global_anchor_ckpt_v2/protected_stop_sweep.lock](../global_anchor_ckpt_v2/protected_stop_sweep.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A132 | [global_anchor_ckpt_v2/stop_calibration.lock](../global_anchor_ckpt_v2/stop_calibration.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A133 | [global_anchor_ckpt_v2/stop_calibration_actions.lock](../global_anchor_ckpt_v2/stop_calibration_actions.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A134 | [global_anchor_ckpt_v2/stop_calibration_actions_add_extended.lock](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A135 | [global_anchor_ckpt_v2/stop_calibration_fine.lock](../global_anchor_ckpt_v2/stop_calibration_fine.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A136 | [global_anchor_ckpt_v2/stop_calibration_quality_first.lock](../global_anchor_ckpt_v2/stop_calibration_quality_first.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A137 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10.lock](../global_anchor_ckpt_v2/stop_calibration_quality_snr10.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A138 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended.lock](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A139 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper.lock](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A140 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03.lock](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |
| A141 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended.lock](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended.lock) | 0.00 MiB | 已完成输出遗留的 0 字节锁文件，本次检查可取得非阻塞独占锁。执行删除前必须再次核对无锁持有者；脚本运行时会重新创建。 |

## B：可选删除，默认保留归档

这些不是无效评测或完全重复结果，而是旧规则下的独有实验。如果仍需要复盘设计演进、失败原因或阈值敏感性，应保留；批准 B 会丢失这些历史原始测量。它们不被当前四份冻结 STOP 测试直接加载，也不是 quality_first 的重选源。

| 编号 | 文件 | 大小 | 不再用于当前主结论的原因及删除代价 |
|---|---|---:|---|
| B001 | [global_anchor_ckpt_v2/stop_calibration.json](../global_anchor_ckpt_v2/stop_calibration.json) | 2.15 MiB | 早期单阈值粗网格，旧选择规则；保留其独有验证扫描记录作历史证据。 仅在明确放弃历史原始测量时删除；这不是因结果较差而判为无效。 |
| B002 | [global_anchor_ckpt_v2/stop_calibration_fine.json](../global_anchor_ckpt_v2/stop_calibration_fine.json) | 5.05 MiB | 第二轮单阈值细网格；已被动作分类双阈值与质量优先规则取代，但有独有扫描点。 仅在明确放弃历史原始测量时删除；这不是因结果较差而判为无效。 |
| B003 | [global_anchor_ckpt_v2/stop_calibration_actions.json](../global_anchor_ckpt_v2/stop_calibration_actions.json) | 2.48 MiB | 20 dB/0% 初始双阈值 16 组合；后续网格改变，当前正式选择不直接依赖它，但它有独有组合。 仅在明确放弃历史原始测量时删除；这不是因结果较差而判为无效。 |
| B004 | [global_anchor_ckpt_v2/stop_calibration_quality_snr10.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr10.json) | 7.70 MiB | 10 dB 两条件初始 750 项验证扫描；最新阈值来自扩展/上界扫描，但此文件包含扩展网格没有的组合。 仅在明确放弃历史原始测量时删除；这不是因结果较差而判为无效。 |
| B005 | [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03.json) | 3.87 MiB | 20 dB/30% 初始 375 项扫描；最新选择采用扩展结果，此文件仍含独有网格点。 仅在明确放弃历史原始测量时删除；这不是因结果较差而判为无效。 |
| B006 | [global_anchor_ckpt_v2/protected_stop_sweep.json](../global_anchor_ckpt_v2/protected_stop_sweep.json) | 5.26 MiB | 早期单阈值冻结测试；当前正式 STOP 结果已采用新规则。历史测试包含独有失败诊断，不等同于新方案的重复记录。 仅在明确放弃历史原始测量时删除；这不是因结果较差而判为无效。 |
| B007 | [global_anchor_ckpt_v2/protected_stop_fine_sweep.json](../global_anchor_ckpt_v2/protected_stop_fine_sweep.json) | 0.59 MiB | 单阈值细化后的冻结测试；后来改为分类动作门限与质量优先选优，有独有旧阈值结果。 仅在明确放弃历史原始测量时删除；这不是因结果较差而判为无效。 |
| B008 | [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep.json](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep.json) | 1.08 MiB | 旧选择规则选 [0.007,0] 的冻结测试；当前质量优先规则为 [0.006,0]。旧方案仍有独有测试记录，不能称为完全重复。 仅在明确放弃历史原始测量时删除；这不是因结果较差而判为无效。 |

## 有用文件的归档结构（批准后新建）

```text
artifacts/
├── logs/
│   ├── training/       # 训练与标注生成控制台
│   ├── evaluation/     # 正式评测控制台
│   └── calibration/    # 当前阈值来源控制台
├── evaluations/
│   ├── encoder/
│   ├── rvq/
│   └── importance/
├── transmission/       # 正式主网格、四组最新 STOP 测试及其报告
├── calibration/        # 当前校准文件和报告
│   └── provenance/     # quality_first 的原始重选来源
├── history/            # 默认保留的旧 STOP 原始 JSON（批准 B 则删）
└── relocation_index.json  # 原路径、新路径、SHA-256 与来源说明
```

模型 best/last、训练结构化日志、训练摘要及训练标注目录原地保留，不改训练依赖路径。所有原始结果内容保持不变，旧路径的历史含义通过迁移索引解释；只更新文档、图文说明生成器中的读取路径和现行命令示例。

### 逐文件归档映射

| 原文件 | 拟归档位置 | 保留原因 |
|---|---|---|
| [clip_semantic_unit_eval_console.log](../clip_semantic_unit_eval_console.log) | `artifacts/logs/evaluation/clip_semantic_unit_eval_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [clip_semantic_unit_train_console.log](../clip_semantic_unit_train_console.log) | `artifacts/logs/training/clip_semantic_unit_train_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_train_console.log](../global_anchor_train_console.log) | `artifacts/logs/training/global_anchor_train_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_rate_sweep_console.log](../global_anchor_v2_rate_sweep_console.log) | `artifacts/logs/evaluation/global_anchor_v2_rate_sweep_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_stop_actions_add_extended_console.log](../global_anchor_v2_stop_actions_add_extended_console.log) | `artifacts/logs/calibration/global_anchor_v2_stop_actions_add_extended_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_stop_quality_first_calibration_console.log](../global_anchor_v2_stop_quality_first_calibration_console.log) | `artifacts/logs/calibration/global_anchor_v2_stop_quality_first_calibration_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_stop_quality_first_test_console.log](../global_anchor_v2_stop_quality_first_test_console.log) | `artifacts/logs/evaluation/global_anchor_v2_stop_quality_first_test_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_stop_quality_snr10_extended_console.log](../global_anchor_v2_stop_quality_snr10_extended_console.log) | `artifacts/logs/calibration/global_anchor_v2_stop_quality_snr10_extended_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_stop_quality_snr10_loss03_test_console.log](../global_anchor_v2_stop_quality_snr10_loss03_test_console.log) | `artifacts/logs/evaluation/global_anchor_v2_stop_quality_snr10_loss03_test_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_stop_quality_snr10_loss0_test_console.log](../global_anchor_v2_stop_quality_snr10_loss0_test_console.log) | `artifacts/logs/evaluation/global_anchor_v2_stop_quality_snr10_loss0_test_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_stop_quality_snr10_loss0_upper_console.log](../global_anchor_v2_stop_quality_snr10_loss0_upper_console.log) | `artifacts/logs/calibration/global_anchor_v2_stop_quality_snr10_loss0_upper_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_stop_quality_snr20_loss03_extended_console.log](../global_anchor_v2_stop_quality_snr20_loss03_extended_console.log) | `artifacts/logs/calibration/global_anchor_v2_stop_quality_snr20_loss03_extended_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_stop_quality_snr20_loss03_test_console.log](../global_anchor_v2_stop_quality_snr20_loss03_test_console.log) | `artifacts/logs/evaluation/global_anchor_v2_stop_quality_snr20_loss03_test_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [global_anchor_v2_train_console.log](../global_anchor_v2_train_console.log) | `artifacts/logs/training/global_anchor_v2_train_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [importance_labels_v3_generation_console.log](../importance_labels_v3_generation_console.log) | `artifacts/logs/training/importance_labels_v3_generation_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [importance_v3_allocation_full_console.log](../importance_v3_allocation_full_console.log) | `artifacts/logs/evaluation/importance_v3_allocation_full_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [importance_v3_eval_console.log](../importance_v3_eval_console.log) | `artifacts/logs/evaluation/importance_v3_eval_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [importance_v3_full_pool_console.log](../importance_v3_full_pool_console.log) | `artifacts/logs/evaluation/importance_v3_full_pool_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [importance_v3_train_console.log](../importance_v3_train_console.log) | `artifacts/logs/training/importance_v3_train_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [rvq_simvq_eval_console.log](../rvq_simvq_eval_console.log) | `artifacts/logs/evaluation/rvq_simvq_eval_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [rvq_simvq_train_console.log](../rvq_simvq_train_console.log) | `artifacts/logs/training/rvq_simvq_train_console.log` | 保留当前训练、标注、正式评测或阈值来源的控制台证据；从项目根目录集中到日志文件夹。 |
| [clip_semantic_unit_ckpt_clean_v2/test_retrieval.json](../clip_semantic_unit_ckpt_clean_v2/test_retrieval.json) | `artifacts/evaluations/encoder/test_retrieval.json` | 当前编码器、量化器或重要度模块的有效评测证据；批内与完整候选库评测分开标注，不能混作同一种 Recall。 |
| [rvq_simvq_ckpt_clean_v2/test_stage_sweep.json](../rvq_simvq_ckpt_clean_v2/test_stage_sweep.json) | `artifacts/evaluations/rvq/test_stage_sweep.json` | 当前编码器、量化器或重要度模块的有效评测证据；批内与完整候选库评测分开标注，不能混作同一种 Recall。 |
| [importance_ckpt_v3/importance_eval_v3.json](../importance_ckpt_v3/importance_eval_v3.json) | `artifacts/evaluations/importance/importance_eval_v3.json` | 当前编码器、量化器或重要度模块的有效评测证据；批内与完整候选库评测分开标注，不能混作同一种 Recall。 |
| [importance_ckpt_v3/allocation_eval_v3_full.json](../importance_ckpt_v3/allocation_eval_v3_full.json) | `artifacts/evaluations/importance/allocation_eval_v3_full.json` | 当前编码器、量化器或重要度模块的有效评测证据；批内与完整候选库评测分开标注，不能混作同一种 Recall。 |
| [importance_ckpt_v3/allocation_eval_v3_full_batches.jsonl](../importance_ckpt_v3/allocation_eval_v3_full_batches.jsonl) | `artifacts/evaluations/importance/allocation_eval_v3_full_batches.jsonl` | 当前编码器、量化器或重要度模块的有效评测证据；批内与完整候选库评测分开标注，不能混作同一种 Recall。 |
| [importance_ckpt_v3/full_pool_retrieval_v3.json](../importance_ckpt_v3/full_pool_retrieval_v3.json) | `artifacts/evaluations/importance/full_pool_retrieval_v3.json` | 当前编码器、量化器或重要度模块的有效评测证据；批内与完整候选库评测分开标注，不能混作同一种 Recall。 |
| [importance_ckpt_v3/full_pool_retrieval_v3_progress.jsonl](../importance_ckpt_v3/full_pool_retrieval_v3_progress.jsonl) | `artifacts/evaluations/importance/full_pool_retrieval_v3_progress.jsonl` | 当前编码器、量化器或重要度模块的有效评测证据；批内与完整候选库评测分开标注，不能混作同一种 Recall。 |
| [global_anchor_ckpt_v2/protected_rate_sweep.json](../global_anchor_ckpt_v2/protected_rate_sweep.json) | `artifacts/transmission/protected_rate_sweep.json` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/protected_rate_sweep.jsonl](../global_anchor_ckpt_v2/protected_rate_sweep.jsonl) | `artifacts/transmission/protected_rate_sweep.jsonl` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/protected_rate_sweep_report/paired_differences.csv](../global_anchor_ckpt_v2/protected_rate_sweep_report/paired_differences.csv) | `artifacts/transmission/protected_rate_sweep_report/paired_differences.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_rate_sweep_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/protected_rate_sweep_report/rate_i2t_R1.pdf) | `artifacts/transmission/protected_rate_sweep_report/rate_i2t_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_rate_sweep_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/protected_rate_sweep_report/rate_i2t_R1.png) | `artifacts/transmission/protected_rate_sweep_report/rate_i2t_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_rate_sweep_report/rate_rsum.pdf](../global_anchor_ckpt_v2/protected_rate_sweep_report/rate_rsum.pdf) | `artifacts/transmission/protected_rate_sweep_report/rate_rsum.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_rate_sweep_report/rate_rsum.png](../global_anchor_ckpt_v2/protected_rate_sweep_report/rate_rsum.png) | `artifacts/transmission/protected_rate_sweep_report/rate_rsum.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_rate_sweep_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/protected_rate_sweep_report/rate_t2i_R1.pdf) | `artifacts/transmission/protected_rate_sweep_report/rate_t2i_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_rate_sweep_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/protected_rate_sweep_report/rate_t2i_R1.png) | `artifacts/transmission/protected_rate_sweep_report/rate_t2i_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_rate_sweep_report/report_info.json](../global_anchor_ckpt_v2/protected_rate_sweep_report/report_info.json) | `artifacts/transmission/protected_rate_sweep_report/report_info.json` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_rate_sweep_report/summary.csv](../global_anchor_ckpt_v2/protected_rate_sweep_report/summary.csv) | `artifacts/transmission/protected_rate_sweep_report/summary.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep.json](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep.json) | `artifacts/transmission/protected_stop_quality_first_sweep.json` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep.jsonl](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep.jsonl) | `artifacts/transmission/protected_stop_quality_first_sweep.jsonl` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/paired_differences.csv](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/paired_differences.csv) | `artifacts/transmission/protected_stop_quality_first_sweep_report/paired_differences.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_i2t_R1.pdf) | `artifacts/transmission/protected_stop_quality_first_sweep_report/rate_i2t_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_i2t_R1.png) | `artifacts/transmission/protected_stop_quality_first_sweep_report/rate_i2t_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_rsum.pdf](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_rsum.pdf) | `artifacts/transmission/protected_stop_quality_first_sweep_report/rate_rsum.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_rsum.png](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_rsum.png) | `artifacts/transmission/protected_stop_quality_first_sweep_report/rate_rsum.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_t2i_R1.pdf) | `artifacts/transmission/protected_stop_quality_first_sweep_report/rate_t2i_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/rate_t2i_R1.png) | `artifacts/transmission/protected_stop_quality_first_sweep_report/rate_t2i_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/report_info.json](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/report_info.json) | `artifacts/transmission/protected_stop_quality_first_sweep_report/report_info.json` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/stop_action_diagnostics.csv) | `artifacts/transmission/protected_stop_quality_first_sweep_report/stop_action_diagnostics.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/summary.csv](../global_anchor_ckpt_v2/protected_stop_quality_first_sweep_report/summary.csv) | `artifacts/transmission/protected_stop_quality_first_sweep_report/summary.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep.json](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep.json) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep.json` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep.jsonl](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep.jsonl) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep.jsonl` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/paired_differences.csv](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/paired_differences.csv) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep_report/paired_differences.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_i2t_R1.pdf) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep_report/rate_i2t_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_i2t_R1.png) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep_report/rate_i2t_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_rsum.pdf](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_rsum.pdf) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep_report/rate_rsum.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_rsum.png](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_rsum.png) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep_report/rate_rsum.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_t2i_R1.pdf) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep_report/rate_t2i_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/rate_t2i_R1.png) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep_report/rate_t2i_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/report_info.json](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/report_info.json) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep_report/report_info.json` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/stop_action_diagnostics.csv) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep_report/stop_action_diagnostics.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/summary.csv](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss03_sweep_report/summary.csv) | `artifacts/transmission/protected_stop_quality_snr10_loss03_sweep_report/summary.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep.json](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep.json) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep.json` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep.jsonl](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep.jsonl) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep.jsonl` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/paired_differences.csv](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/paired_differences.csv) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep_report/paired_differences.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_i2t_R1.pdf) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep_report/rate_i2t_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_i2t_R1.png) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep_report/rate_i2t_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_rsum.pdf](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_rsum.pdf) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep_report/rate_rsum.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_rsum.png](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_rsum.png) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep_report/rate_rsum.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_t2i_R1.pdf) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep_report/rate_t2i_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/rate_t2i_R1.png) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep_report/rate_t2i_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/report_info.json](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/report_info.json) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep_report/report_info.json` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/stop_action_diagnostics.csv) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep_report/stop_action_diagnostics.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/summary.csv](../global_anchor_ckpt_v2/protected_stop_quality_snr10_loss0_sweep_report/summary.csv) | `artifacts/transmission/protected_stop_quality_snr10_loss0_sweep_report/summary.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep.json](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep.json) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep.json` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep.jsonl](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep.jsonl) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep.jsonl` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/paired_differences.csv](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/paired_differences.csv) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep_report/paired_differences.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_i2t_R1.pdf) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep_report/rate_i2t_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_i2t_R1.png) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep_report/rate_i2t_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_rsum.pdf](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_rsum.pdf) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep_report/rate_rsum.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_rsum.png](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_rsum.png) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep_report/rate_rsum.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_t2i_R1.pdf) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep_report/rate_t2i_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/rate_t2i_R1.png) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep_report/rate_t2i_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/report_info.json](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/report_info.json) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep_report/report_info.json` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/stop_action_diagnostics.csv) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep_report/stop_action_diagnostics.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/summary.csv](../global_anchor_ckpt_v2/protected_stop_quality_snr20_loss03_sweep_report/summary.csv) | `artifacts/transmission/protected_stop_quality_snr20_loss03_sweep_report/summary.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_actions_add_extended.json](../global_anchor_ckpt_v2/stop_calibration_actions_add_extended.json) | `artifacts/calibration/provenance/stop_calibration_actions_add_extended.json` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first.json](../global_anchor_ckpt_v2/stop_calibration_quality_first.json) | `artifacts/calibration/stop_calibration_quality_first.json` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first.jsonl](../global_anchor_ckpt_v2/stop_calibration_quality_first.jsonl) | `artifacts/calibration/stop_calibration_quality_first.jsonl` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/calibration_candidates.csv](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/calibration_candidates.csv) | `artifacts/calibration/stop_calibration_quality_first_report/calibration_candidates.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/paired_differences.csv](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/paired_differences.csv) | `artifacts/calibration/stop_calibration_quality_first_report/paired_differences.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_i2t_R1.pdf) | `artifacts/calibration/stop_calibration_quality_first_report/rate_i2t_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_i2t_R1.png) | `artifacts/calibration/stop_calibration_quality_first_report/rate_i2t_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_rsum.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_rsum.pdf) | `artifacts/calibration/stop_calibration_quality_first_report/rate_rsum.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_rsum.png](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_rsum.png) | `artifacts/calibration/stop_calibration_quality_first_report/rate_rsum.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_t2i_R1.pdf) | `artifacts/calibration/stop_calibration_quality_first_report/rate_t2i_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/rate_t2i_R1.png) | `artifacts/calibration/stop_calibration_quality_first_report/rate_t2i_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/report_info.json](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/report_info.json) | `artifacts/calibration/stop_calibration_quality_first_report/report_info.json` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/stop_action_diagnostics.csv) | `artifacts/calibration/stop_calibration_quality_first_report/stop_action_diagnostics.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_first_report/summary.csv](../global_anchor_ckpt_v2/stop_calibration_quality_first_report/summary.csv) | `artifacts/calibration/stop_calibration_quality_first_report/summary.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended.json) | `artifacts/calibration/stop_calibration_quality_snr10_extended.json` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended.jsonl](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended.jsonl) | `artifacts/calibration/stop_calibration_quality_snr10_extended.jsonl` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/calibration_candidates.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/calibration_candidates.csv) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/calibration_candidates.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/paired_differences.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/paired_differences.csv) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/paired_differences.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_i2t_R1.pdf) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/rate_i2t_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_i2t_R1.png) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/rate_i2t_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_rsum.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_rsum.pdf) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/rate_rsum.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_rsum.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_rsum.png) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/rate_rsum.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_t2i_R1.pdf) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/rate_t2i_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/rate_t2i_R1.png) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/rate_t2i_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/report_info.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/report_info.json) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/report_info.json` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/stop_action_diagnostics.csv) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/stop_action_diagnostics.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/summary.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_extended_report/summary.csv) | `artifacts/calibration/stop_calibration_quality_snr10_extended_report/summary.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper.json) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper.json` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper.jsonl](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper.jsonl) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper.jsonl` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/calibration_candidates.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/calibration_candidates.csv) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/calibration_candidates.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/paired_differences.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/paired_differences.csv) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/paired_differences.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_i2t_R1.pdf) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/rate_i2t_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_i2t_R1.png) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/rate_i2t_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_rsum.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_rsum.pdf) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/rate_rsum.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_rsum.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_rsum.png) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/rate_rsum.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_t2i_R1.pdf) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/rate_t2i_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/rate_t2i_R1.png) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/rate_t2i_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/report_info.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/report_info.json) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/report_info.json` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/stop_action_diagnostics.csv) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/stop_action_diagnostics.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/summary.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr10_loss0_upper_report/summary.csv) | `artifacts/calibration/stop_calibration_quality_snr10_loss0_upper_report/summary.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended.json) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended.json` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended.jsonl](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended.jsonl) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended.jsonl` | 当前正式传输结果、冻结阈值来源或其必要的重选溯源；文件内容保持逐字节不变，迁移信息另存索引。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/calibration_candidates.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/calibration_candidates.csv) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/calibration_candidates.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/paired_differences.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/paired_differences.csv) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/paired_differences.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_i2t_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_i2t_R1.pdf) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/rate_i2t_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_i2t_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_i2t_R1.png) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/rate_i2t_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_rsum.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_rsum.pdf) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/rate_rsum.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_rsum.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_rsum.png) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/rate_rsum.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_t2i_R1.pdf](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_t2i_R1.pdf) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/rate_t2i_R1.pdf` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_t2i_R1.png](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/rate_t2i_R1.png) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/rate_t2i_R1.png` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/report_info.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/report_info.json) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/report_info.json` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/stop_action_diagnostics.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/stop_action_diagnostics.csv) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/stop_action_diagnostics.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/summary.csv](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03_extended_report/summary.csv) | `artifacts/calibration/stop_calibration_quality_snr20_loss03_extended_report/summary.csv` | 当前正式结果的表格、动作诊断或曲线，应与原始结果集中存放。 |
| [global_anchor_ckpt_v2/stop_calibration.json](../global_anchor_ckpt_v2/stop_calibration.json) | `artifacts/history/stop_calibration.json` | 默认保留该轮独有原始测量供失败诊断、网格来源和方法演进追溯；它不属于当前正式结论。 批准 B 时此项改为删除。 |
| [global_anchor_ckpt_v2/stop_calibration_fine.json](../global_anchor_ckpt_v2/stop_calibration_fine.json) | `artifacts/history/stop_calibration_fine.json` | 默认保留该轮独有原始测量供失败诊断、网格来源和方法演进追溯；它不属于当前正式结论。 批准 B 时此项改为删除。 |
| [global_anchor_ckpt_v2/stop_calibration_actions.json](../global_anchor_ckpt_v2/stop_calibration_actions.json) | `artifacts/history/stop_calibration_actions.json` | 默认保留该轮独有原始测量供失败诊断、网格来源和方法演进追溯；它不属于当前正式结论。 批准 B 时此项改为删除。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr10.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr10.json) | `artifacts/history/stop_calibration_quality_snr10.json` | 默认保留该轮独有原始测量供失败诊断、网格来源和方法演进追溯；它不属于当前正式结论。 批准 B 时此项改为删除。 |
| [global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03.json](../global_anchor_ckpt_v2/stop_calibration_quality_snr20_loss03.json) | `artifacts/history/stop_calibration_quality_snr20_loss03.json` | 默认保留该轮独有原始测量供失败诊断、网格来源和方法演进追溯；它不属于当前正式结论。 批准 B 时此项改为删除。 |
| [global_anchor_ckpt_v2/protected_stop_sweep.json](../global_anchor_ckpt_v2/protected_stop_sweep.json) | `artifacts/history/protected_stop_sweep.json` | 默认保留该轮独有原始测量供失败诊断、网格来源和方法演进追溯；它不属于当前正式结论。 批准 B 时此项改为删除。 |
| [global_anchor_ckpt_v2/protected_stop_fine_sweep.json](../global_anchor_ckpt_v2/protected_stop_fine_sweep.json) | `artifacts/history/protected_stop_fine_sweep.json` | 默认保留该轮独有原始测量供失败诊断、网格来源和方法演进追溯；它不属于当前正式结论。 批准 B 时此项改为删除。 |
| [global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep.json](../global_anchor_ckpt_v2/protected_stop_actions_add_extended_sweep.json) | `artifacts/history/protected_stop_actions_add_extended_sweep.json` | 默认保留该轮独有原始测量供失败诊断、网格来源和方法演进追溯；它不属于当前正式结论。 批准 B 时此项改为删除。 |

## 明确保留、不在本轮删除范围

- 全部 best/、last/ 检查点及其 tokenizer、processor、training_metrics 文件
- 各模型目录的 train_log.jsonl、training_log.jsonl、summary.json、training_summary.json、run_config.json
- importance_labels_v3/ 全部训练标注分片、manifest.json 和 generation_log.jsonl
- 26-9-22.pdf、源码、测试、configs 和 docs/project_overview/ 分享报告

## 执行约束

- 仅执行用户批准的 A 和/或 B，以及批准的归档动作。
- 执行前核对清单 SHA-256；文件有变化则暂停该项并报告。
- 删除锁文件前重新检查未被持有；不删除活动任务锁。
- 先写旧路径→新路径索引，并记录重复源 JSON 的元数据，再执行整理。
- 原始评测和校准 JSON/JSONL 字节不变，避免破坏 calibration_sha256 等溯源。
- 更新 docs/task_utility_importance.md 与 docs/project_overview/generate_overview.py 的路径入口、说明链接并重建图文说明；不修改模型、算法或协议源码。
- 模型和训练数据路径维持原状；不改训练检查点内嵌的依赖。
- 脚本已有命令行 --output/--stop-calibration/--resume-from 可指向新目录，文档使用显式路径，不改核心评测脚本以免指纹失配。

## 批准方式

- `批准 A 并整理`：删除 A，保留 B 并归档；这是建议方案。
- `批准 A+B 并整理`：额外放弃 B 中 8 个旧 STOP 原始测量 JSON。
- 也可以按编号排除某项，例如 `批准 A 并整理，但保留 A001`。

逐文件字节数、SHA-256、覆盖关系与完整归档映射另见 [cleanup_review_2026-10-15.json](cleanup_review_2026-10-15.json)。
