"""Build an offline, evidence-based project briefing from saved experiment JSON."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATE = "2026-10-15"


def read(path):
    return json.loads((ROOT / path).read_text())


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


SOURCES = {
    "encoder": "artifacts/evaluations/encoder/test_retrieval.json",
    "rvq": "artifacts/evaluations/rvq/test_stage_sweep.json",
    "importance": "artifacts/evaluations/importance/importance_eval_v3.json",
    "allocation": "artifacts/evaluations/importance/full_pool_retrieval_v3.json",
    "rate": "artifacts/transmission/protected_rate_sweep.json",
    "20/0": "artifacts/transmission/protected_stop_quality_first_sweep.json",
    "10/0": "artifacts/transmission/protected_stop_quality_snr10_loss0_sweep.json",
    "10/0.3": "artifacts/transmission/protected_stop_quality_snr10_loss03_sweep.json",
    "20/0.3": "artifacts/transmission/protected_stop_quality_snr20_loss03_sweep.json",
}
COMPONENTS = [
    ("图文特征与语义单元", "已训练 · 已测", "从图片和句子中提取可比较的特征，再各聚合成 8 个语义单元。可理解为把内容整理成 8 份可单独传输的线索。", "CLIP ViT-B/32 冻结；使用倒数第二层 token；内容驱动的共享集合聚合器，配合检索、多样性、协方差和 OT 对齐约束。单元编号不是固定的物体类别。", ["models/semantic_unit_encoder.py", "modules/clip_backbone.py", "modules/semantic_aggregator.py", "modules/losses.py"]),
    ("分层离散量化", "已训练 · 已测", "把连续向量变成短索引。先传粗略信息，有预算再补细节；接收端必须从第一层连续收到才能使用后续层。", "局部 RVQ-SimVQ：每单元 8 级、每级 256 码字，即 8 bit/级。完整局部有效载荷为 8×8×8=512 bit/对象，尚未包含包头、CRC、锚点和保护。", ["modules/rvq_simvq.py", "scripts/train_rvq_simvq.py", "scripts/eval_rvq_simvq.py"]),
    ("任务重要度预测 V3", "已训练 · 已测", "学习判断下一份信息对“找对图或文字”有多大帮助，决定优先发什么。", "以冻结接收端的反事实任务收益训练，结合本模态、配对模态、当前重构和下一层候选，联合排序图文合法动作；输出是任务效用的排序代理，不能直接当成真实损失或恢复概率。", ["modules/counterfactual_importance.py", "scripts/build_counterfactual_labels.py", "scripts/train_counterfactual_importance.py"]),
    ("全局锚点 V2", "已训练 · 已测", "给接收端一份整体内容摘要，补充局部线索；这份摘要也要压缩、计费并通过信道。", "完整 16 级锚点打为一个包，128 bit 索引 + 16 bit 包头 + 16 bit CRC，独立发送 3 份共 480 bit。主实验没有免费的干净全局特征旁路。", ["scripts/train_global_anchor.py", "modules/packet_protection.py"]),
    ("预算调度与不等保护", "已实现 · 已测", "在固定费用上限内，选择补充新细节还是给已有关键包多发副本。", "确定性贪心调度以期望代理收益/新增线上比特选择动作，并计算基础层对后续层的依赖。保护为 1/2/3 份真实副本；每份独立过信道并计费。不是已实现的 LDPC/Polar 编码。", ["modules/packet_protection.py"]),
    ("信道与包状态", "已实现 · 已测", "模拟无线衰落和随机丢包，标记收到、丢失及因前缀断裂而无法解码的包。", "支持无损、IID 擦除和块 Rayleigh 信道；主实验组合独立副本衰落与额外 IID 丢包，CRC 理想检错。清单与反馈采用已计费可靠控制信道假设。", ["channels/base_channel.py", "channels/rayleigh_packet_channel.py", "channels/packet_erasure_channel.py", "channels/identity_channel.py", "modules/packet_protection.py"]),
    ("接收重构与双向检索", "已实现 · 已测", "只用收到的索引还原整体和局部特征，在完整候选库里用图片找文字、用文字找图片。", "全局归一化余弦分数与局部 Sinkhorn OT 匹配分数融合；当前权重约为 37.9% / 62.1%。输出是检索排序，不生成原始图片或句子。", ["receiver/retrieval_receiver.py", "modules/retrieval_head.py", "modules/ot_matching.py", "scripts/eval_importance_full_retrieval.py"]),
    ("验证集 STOP 策略", "已校准 · 已测", "当继续加细节或继续保护不值得时，停止可选动作，保留预算；也可以转去执行另一类有价值的动作。", "新增层与追加保护各有门限，按信道在验证集选定后冻结到测试集。四种信道的最新测试均完成。它控制发送决策，不是纠错后的任务验收。", ["utils/stop_calibration.py", "modules/packet_protection.py", "scripts/eval_protected_transmission.py"]),
    ("有限包级重传", "已有接口 · 主实验未启用", "可对丢失的锚点或满足前序依赖的局部包补发一次。", "额外重传预算与 32 bit NACK 分别计费；有相关单测。当前引用的多预算正式结果 max_retransmissions=0，不能据此宣称重传收益，更不是任务验收驱动的重传闭环。", ["modules/packet_protection.py", "tests/test_packet_protection.py"]),
    ("实验管理与统计", "已实现 · 已测", "保存模型、数据和代码指纹，支持中断续跑、配对比较、置信区间及表图导出。", "固定测试集 1000 图/5000 文本。主网格 5 预算×4 信道×5 策略×10 实现=1000 组，加 2 个非同预算无信道参考，共 1002/1002。", ["utils/checkpoints.py", "utils/transmission_reporting.py", "scripts/eval_protected_transmission.py", "tests/test_transmission_reporting.py"]),
    ("跨模态纠错与验收回退", "手册规划 · 尚未接入", "目标是利用收到的另一模态线索修复缺失或可疑索引，再判断修复是否值得接受，否则回退或请求重传。", "当前未发现候选索引搜索、修复触发、任务验收、接受/拒绝回退构成的端到端纠错流程。已有跨模态恢复代理和 OT 匹配不等于已完成纠错。", ["26-9-22.pdf", "modules/counterfactual_importance.py"]),
]


def build_data():
    raw = {k: read(p) for k, p in SOURCES.items()}
    rate = raw["rate"]
    assert rate["status"] == "complete" and rate["progress"] == {"completed": 1002, "expected": 1002}
    data = {"date": DATE, "budgets": rate["bit_budgets"], "conditions": {}, "components": COMPONENTS,
            "encoder": raw["encoder"]["metrics"], "importance": raw["importance"]["fresh_next_action_utility"],
            "rvq": [{"stage": x["stage"], "unit_rsum": x["quantized_metrics"]["unit_only"]["rsum"]} for x in raw["rvq"]["stage_sweep"]],
            "baselines": {k: rate["results"][k] for k in ["oracle_clean_global", "quantized_no_channel"]},
            "sources": {k: {"path": p, "sha256": digest(p)} for k, p in SOURCES.items()},
            "provenance": {}}
    for snr, loss in [(20, 0), (10, 0), (20, 0.3), (10, 0.3)]:
        key = f"{snr}/{loss}"
        stop = raw[key]
        assert stop["status"] == "complete" and stop["progress"]["completed"] == stop["progress"]["expected"]
        c = {"snr": snr, "loss": loss, "series": {}, "differences": {}, "stop_progress": stop["progress"],
             "threshold": stop["frozen_stop_thresholds"][f"snr_{snr}/loss_{loss}"]}
        for policy in rate["policies"] + ["predicted_stop_split"]:
            source = stop if policy == "predicted_stop_split" else rate
            series = []
            for b in data["budgets"]:
                prefix = f"bits_{b}/snr_{snr}/loss_{loss}"
                v = source["summary"][f"{prefix}/{policy}"]
                series.append({"budget": b, **{k: v[k] for k in ["rsum", "i2t_R@1", "t2i_R@1", "image.bits_per_object", "text.bits_per_object"]}})
                # Imported no-STOP controls in current-code STOP files must match the original measurements.
                if policy == "predicted":
                    assert v["rsum"] == stop["summary"][f"{prefix}/predicted"]["rsum"]
            c["series"][policy] = series
        for b in data["budgets"]:
            prefix = f"bits_{b}/snr_{snr}/loss_{loss}"
            c["differences"][str(b)] = {p: rate["paired_differences"][f"{prefix}/predicted_minus_{p}"]["rsum"] for p in ["uniform", "attention", "random", "predicted_no_uep"]}
            c["differences"][str(b)]["stop"] = stop["paired_differences"][f"{prefix}/predicted_stop_split_minus_predicted"]["rsum"]
        data["conditions"][key] = c
    for name in ["rate", "20/0", "10/0", "20/0.3", "10/0.3"]:
        x = raw[name]
        data["provenance"][name] = {"source_match": {p: digest(p) == h for p, h in x["source_sha256"].items()},
            "checkpoint_match": {k: digest(str(Path(v["path"]).relative_to(ROOT))) == v["sha256"] for k, v in x["checkpoints"].items()}}
    (OUT / "evidence.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    return data


def architecture():
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="840" viewBox="0 0 1440 840" role="img" aria-labelledby="title desc">',
             '<title id="title">SSQA 当前系统流程与未完成部分</title><desc id="desc">从图文语义单元到预算保护传输，再到接收端检索。跨模态纠错、验收回退尚未接入。</desc>',
             '<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="none" stroke="#297867" stroke-width="1.4"/></marker></defs>',
             '<rect width="1440" height="840" fill="#f5f3eb"/>',
             '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">',
             '<text x="55" y="65" font-size="15" fill="#297867" letter-spacing="3">SSQA / SYSTEM MAP / 2026.10.15</text>',
             '<text x="55" y="112" font-size="34" font-weight="700" fill="#172c28">传输关键线索，在丢包后继续完成图文检索</text>',
             '<text x="55" y="148" font-size="18" fill="#5d6a65">实线：当前已跑通的仿真流程　　虚线：研究手册规划，尚未接入</text>']

    def box(x, y, w, title, lines, dark=False, dashed=False):
        fill = '#173c33' if dark else '#fffef8'
        stroke = '#a6afa4' if dashed else '#297867'
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="122" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="1.6" {"stroke-dasharray=\"7 6\"" if dashed else ""}/>')
        parts.append(f'<text x="{x+20}" y="{y+35}" font-size="21" font-weight="700" fill="{"#e5f0c4" if dark else "#172c28"}">{title}</text>')
        for i, line in enumerate(lines):
            parts.append(f'<text x="{x+20}" y="{y+66+i*25}" font-size="16" fill="{"#dfebe4" if dark else "#53655e"}">{line}</text>')

    def arrow(x1, y1, x2, y2, dashed=False):
        parts.append(f'<path d="M{x1} {y1}L{x2} {y2}" fill="none" stroke="#297867" stroke-width="2" marker-end="url(#arrow)" {"stroke-dasharray=\"6 6\"" if dashed else ""}/>')

    box(55, 200, 275, '01 图像 / 文字 → 线索', ['冻结 CLIP + 共享聚合器', '每种模态各 8 个语义单元'])
    box(380, 200, 290, '02 连续向量 → 离散索引', ['局部：8 级 RVQ-SimVQ', '整体：16 级量化全局锚点'])
    box(720, 200, 300, '03 重要度 + 预算调度', ['先发什么？补细节还是多保护？', '验证集校准新增 / 保护门限'], dark=True)
    box(1070, 200, 315, '04 打包并重复保护', ['局部包 1 / 2 / 3 份；锚点 3 份', '索引、包头、CRC、清单均计费'])
    for a, b in [(330, 380), (670, 720), (1020, 1070)]:
        arrow(a, 261, b-8, 261)
    parts.append('<path d="M1227 322V382" stroke="#297867" stroke-width="2" marker-end="url(#arrow)"/>')
    box(1070, 390, 315, '05 非理想信道', ['每副本独立块 Rayleigh 衰落', '叠加 IID 丢包；理想 CRC 检错'])
    box(720, 390, 300, '06 收到索引 → 重构', ['锚点整包恢复；局部按前缀解码', '缺失与前缀断裂被显式记录'])
    box(380, 390, 290, '07 图文双向检索', ['整体余弦 + 局部 OT 匹配', '完整库：1000 图 / 5000 文本'], dark=True)
    box(55, 390, 275, '08 指标与对照实验', ['Recall@K、Rsum、实际比特', '配对差值、置信区间、goodput'])
    for a, b in [(1070, 1020), (720, 670), (380, 330)]:
        arrow(a, 451, b+8, 451)
    parts.append('<path d="M870 512V548H527V585" stroke="#9ba79d" stroke-width="1.7" stroke-dasharray="7 6" fill="none"/>')
    box(380, 590, 640, '下一研究阶段：跨模态修复 → 任务验收 → 回退 / 重传', ['从另一模态生成候选索引，判断修复是否可靠且有助于任务', '当前有限包级重传已有接口，但主网格关闭；任务验收闭环未实现'], dashed=True)
    parts += ['<text x="55" y="775" font-size="18" font-weight="700" fill="#172c28">当前定位：具备实验支撑的语义传输仿真原型</text>',
              '<text x="55" y="808" font-size="15" fill="#637067">已有流程传递的是任务特征，输出检索排序；跨模态纠错效果、真实链路与多数据集泛化仍待验证。</text>', '</g></svg>']
    svg = ''.join(parts)
    (OUT / "architecture.svg").write_text(svg)
    return svg


def plots(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    names = {'predicted': 'Importance + protection', 'uniform': 'Uniform + protection', 'predicted_no_uep': 'Importance, no local repeats', 'predicted_stop_split': 'Validation-calibrated STOP'}
    colors = {'predicted': '#207663', 'uniform': '#8a8f84', 'predicted_no_uep': '#c26c40', 'predicted_stop_split': '#153a32'}
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.5), sharex=True, sharey=True)
    for ax, (key, c) in zip(axes.flat, data['conditions'].items()):
        for p, label in names.items():
            s = c['series'][p]
            y = [v['rsum']['mean'] for v in s]
            err = [[v['rsum']['mean']-v['rsum']['ci95_low'] for v in s], [v['rsum']['ci95_high']-v['rsum']['mean'] for v in s]]
            ax.errorbar(data['budgets'], y, yerr=err, label=label, color=colors[p], marker='D' if p.endswith('split') else 'o', markersize=4, linewidth=1.8, linestyle='--' if p.endswith('split') else '-', capsize=2)
        ax.set_title(f"SNR {c['snr']} dB | additional IID loss {c['loss']:.0%}", loc='left', fontweight='bold')
        ax.grid(alpha=.18); ax.set_xticks(data['budgets']); ax.set_ylim(150, 450)
        ax.set_xlabel('Wire-bit budget cap / object'); ax.set_ylabel('Rsum (0-600, higher is better)')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .054), ncol=2, frameon=False)
    fig.suptitle('SSQA | Task quality under a fixed transmission budget', fontsize=17, fontweight='bold')
    fig.text(.5, .015, '1000 images / 5000 captions; 10 paired channel draws; pointwise 95% t intervals.\nFixed model and dataset; STOP uses per-channel validation thresholds. Clean references omitted: not budget-matched.', ha='center', fontsize=8.5)
    fig.subplots_adjust(left=.075, right=.98, top=.90, bottom=.20, hspace=.34, wspace=.18)
    fig.savefig(OUT / 'results.png', dpi=180)
    fig.savefig(OUT / 'results.pdf')
    plt.close(fig)


def markdown(data):
    lines = ['# SSQA 项目组件、功能与当前进展', '', f'核查日期：{DATE}。依据当前代码、现行手册 `26-9-22.pdf`、训练日志和已保存评测。此次未重训或重跑大型评测。', '',
             '## 给初次了解者的一分钟介绍', '',
             'SSQA 研究的是：图像和文字经过带宽受限、会衰落和丢包的链路后，怎样仍能完成图文检索。它把内容压成离散的语义线索，让更有任务价值的信息优先获得比特和保护，接收端再用实际收到的信息找匹配的图或文字。', '',
             '**当前已经完成带完整候选库实验的“语义编码—离散量化—重要度分配—保护传输—接收检索”仿真流程；跨模态纠错、纠错验收和回退协议尚未完成。** 当前应称为有实验支撑的研究仿真原型。', '',
             '输入是图像或句子，发送端的分配还使用已知配对模态作上下文；输出是检索排序。现阶段没有验证脱离配对上下文的通用单模态发送，也不重建原始图片或文本。', '',
             '![当前系统架构](architecture.svg)', '', '## 组件与作用', '', '| 组件 | 状态 | 对外说明 |', '|---|---|---|']
    for title, state, simple, technical, paths in COMPONENTS:
        lines.append(f'| {title} | {state} | {simple} |')
    lines += ['', '## 做得怎么样：已有数据支持的结论', '',
              '测试为 Flickr30K 自定义划分，1000 张独立图片、5000 条描述。图片找文字和文字找图片各计算 Recall@1/5/10；Rsum 是这六个百分数的和，范围 0–600，**不是正确率百分比**。以下是固定模型、固定测试集下 10 次独立信道实现的均值。', '',
              '### 1. 相同预算下，重要度分配比均匀分配更有效', '',
              '2048 bit/对象，均包含量化锚点、清单、包头、CRC 与重复保护；两策略实际平均发送量在该档均为 2048 bit。', '',
              '| 信道 SNR / 额外 IID 丢包率 | 重要度+保护 Rsum | 均匀+保护 Rsum | 配对增益 [95% CI] | 相对均匀提升 | 图→文 R@1 / 文→图 R@1 |',
              '|---|---:|---:|---|---:|---|']
    for c in data['conditions'].values():
        p, u = c['series']['predicted'][2], c['series']['uniform'][2]
        d = c['differences']['2048']['uniform']
        lines.append(f"| {c['snr']} dB / {c['loss']:.0%} | {p['rsum']['mean']:.3f} | {u['rsum']['mean']:.3f} | +{d['mean']:.3f} [{d['ci95_low']:.3f}, {d['ci95_high']:.3f}] | +{d['mean']/u['rsum']['mean']*100:.2f}% | {p['i2t_R@1']['mean']:.2f}% / {p['t2i_R@1']['mean']:.2f}% |")
    lines += ['', '在已完成的 20 个预算/信道条件下，重要度+保护的平均 Rsum 均高于均匀、注意力和随机分配。这是这些对照内的结论，未做外部方法的同协议复现，不能据此宣称领域最优。', '',
              '### 2. 重复保护在较差信道下确有作用', '',
              '在 10 dB / 额外丢包 30% / 2048 bit 条件下，重要度+保护为 284.944，取消局部重复保护为 180.606，配对差 +104.338，95% CI [102.717, 105.959]。两者的全局锚点保护相同。20 dB / 额外丢包 0% 的对应差只有 +0.032，区间 [-0.077, 0.141]，不能声称每种信道都需要更多重复保护。', '',
              '### 3. STOP 的收益依赖信道和预算，主要是动作取舍改善', '',
              '以下统一看 3072 bit 上限；实际比特为每对象图/文均值等权平均，节省相对同条件无 STOP 的实际发送量计算。', '',
              '| 信道 | 冻结阈值 [新增层, 保护] | 无 STOP → STOP Rsum | 配对差 [95% CI] | 实际平均 bit：无 STOP → STOP | 节省 |',
              '|---|---|---|---|---|---:|']
    for c in data['conditions'].values():
        a, b = c['series']['predicted'][-1], c['series']['predicted_stop_split'][-1]
        bits = lambda r: (r['image.bits_per_object']['mean']+r['text.bits_per_object']['mean'])/2
        d = c['differences']['3072']['stop']
        lines.append(f"| {c['snr']} dB / {c['loss']:.0%} | {c['threshold']} | {a['rsum']['mean']:.3f} → {b['rsum']['mean']:.3f} | +{d['mean']:.3f} [{d['ci95_low']:.3f}, {d['ci95_high']:.3f}] | {bits(a):.3f} → {bits(b):.3f} | {(1-bits(b)/bits(a))*100:.3f}% |")
    lines += ['', '20 dB / 0% 时无 STOP 的高预算退化得到缓解，但 2048 bit 时 STOP 仍下降 0.270 Rsum。其 3072 bit 档节省约 0.003%，主要收益来自细节/保护动作的重新取舍，不能概括为“大幅省比特”。另外三种信道在 3072 bit 档约省 3.55%–5.03%。保护门限为 0 不表示禁用保护。', '',
              '![四种信道下的质量与预算曲线](results.png)', '',
              '### 4. 编码与量化已有效，但存在有损压缩代价', '',
              '无信道语义编码器：全局分支 Rsum 431.58、局部单元 443.06、融合 473.52；融合相对全局提升 41.94（9.72%）。这是表示质量的消融结果，不是同预算链路收益。', '',
              '局部量化的 unit-only Rsum 从 1 级 253.34 随前缀增加升至 8 级 412.22；未量化局部为 443.06，量化下降 30.84（6.96%）。早期保留干净全局特征的融合分数 450.42 只能作为 Oracle 诊断。当前完整量化、无信道参考为 429.66，两者均使用全部局部层，不能直接视作同预算信道对照。', '',
              'V3 标签级联合下一动作：Top-1 35.12%，随机期望 8.43%；Top-3 命中 66.02%，随机期望 25.28%；预测动作收益 0.01027，随机 0.00223。这说明排序学到了信号，最终有效性仍以上面的完整检索结果为准。', '',
              '## 当前做到哪一步', '',
              '1. 已完成语义单元和任务头训练、局部 RVQ 训练、V3 反事实标注与重要度训练、V2 全局锚点训练。',
              '2. 已完成按总线上比特预算的保护传输与完整候选库检索；主网格 1002/1002。',
              '3. 四种信道的 STOP 验证校准与冻结测试均完成；文件内计数分别为 152/152、102/102、152/152、152/152（各文件包含复用记录，不能直接相加当独立实验量）。',
              '4. 有限包级重传接口和单测存在，正式引用的网格关闭重传，未证明其系统收益。',
              '5. 手册中的“跨模态候选索引修复→任务验收→拒绝回退→必要时重传”尚未接入；它是完整研究主线的主要待完成部分。', '',
              '## 解读边界与下一阶段应验证的事项', '',
              '- 当前仿真假设各副本独立衰落/丢包、CRC 理想检错、控制清单与反馈可靠且计费；没有真实无线链路、具体 FEC 比特编解码或突发相关丢包验证。时延是链路速率与 RTT 的估算，不是设备实测。',
              '- 发送端已知配对模态作为重要度上下文，接收端评分只使用收到表示。部署需求若不允许发送端拥有配对上下文，需要另做实验。',
              '- 当前主要证据来自单一数据集、固定训练检查点；置信区间只包含信道随机性，未包含训练种子或数据抽样差异；是逐点区间，未作多重比较校正。',
              '- 测试集曾多次用于诊断设计，应使用新的独立留出集确认最终泛化；验证集阈值选择本身不能消除这一研究过程中的适应性。',
              '- 当前单元具有集合结构，尚不能把单元直接解释为稳定的“人/车/动作”标签，也不能由 OT 对齐直接推断可恢复性。',
              '- 建议下一里程碑：显式定位缺失 (模态, 单元, stage)，用另一模态生成候选索引，接入只依赖接收端可观测信息的验收/回退，最后与无修复、仅保护、仅重传做同预算消融。此为建议，没有修改研究路线或训练实现。', '',
              '## 文档与实验来源', '',
              '现行手册为 `26-9-22.pdf`。当前实验入口见 `docs/task_utility_importance.md` 顶部。2026-10-15 已按批准的 A 清理并归档，旧路径可通过 `artifacts/relocation_index.json` 查询；历史步骤中的进度描述不代表当前状态。V1 的历史评分曾被修正，此处不使用旧 V1 数值比较性能。', '',
              '原多预算网格的部分调度/报告源码指纹早于当前代码；最新四份 STOP 结果显式记录历史无 STOP 对照的复用来源。当前评测入口已统一输出路径，因此部分源码指纹与原实验不同；本次仅路径改动已通过精确指纹登记兼容，未知计算变化仍拒绝复用。报告核对了复用对照均值及其区间，并核验四个模型文件 SHA-256。这里是历史实验审阅，未重算全部信道样本。', '']
    for title, state, simple, technical, paths in COMPONENTS:
        lines += [f'### {title}', '', technical, '', '代码或设计依据：' + '、'.join(f'[{p}](../../{p})' for p in paths), '']
    lines += ['### 数字来源', '']
    for name, src in data['sources'].items():
        lines.append(f"- [{name}：{src['path']}](../../{src['path']})；SHA-256 `{src['sha256']}`。")
    lines += ['', '完整提取数据与核验状态见 [evidence.json](evidence.json)。交互说明见 [index.html](index.html)。', '', '默认输出与源码兼容说明见 [output_paths.md](../output_paths.md)。测试和浏览器核查见 [verification.json](verification.json)。']
    (OUT / 'README.md').write_text('\n'.join(lines)+'\n')


def webpage(data, svg):
    template = (OUT / 'template.html').read_text()
    content = template.replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('</', '<\\/')).replace('__ARCHITECTURE__', svg)
    (OUT / 'index.html').write_text(content)


def print_briefing(data, svg):
    """Four fixed A4 pages, independent of responsive screen layout."""
    rows, stops = [], []
    for c in data['conditions'].values():
        p, u = c['series']['predicted'][2], c['series']['uniform'][2]
        d = c['differences']['2048']['uniform']
        rows.append(f"<tr><td>{c['snr']} dB / {c['loss']:.0%}</td><td>{p['rsum']['mean']:.3f}</td><td>{u['rsum']['mean']:.3f}</td><td>+{d['mean']:.3f} [{d['ci95_low']:.3f}, {d['ci95_high']:.3f}]</td><td>+{d['mean']/u['rsum']['mean']*100:.2f}%</td></tr>")
        a, b = c['series']['predicted'][-1], c['series']['predicted_stop_split'][-1]
        bits = lambda v: (v['image.bits_per_object']['mean']+v['text.bits_per_object']['mean'])/2
        stops.append(f"<tr><td>{c['snr']} dB / {c['loss']:.0%}</td><td>{a['rsum']['mean']:.3f} → {b['rsum']['mean']:.3f}</td><td>{bits(a):.3f} → {bits(b):.3f}</td><td>{(1-bits(b)/bits(a))*100:.3f}%</td></tr>")
    components = ''.join('<tr><td><b>'+html.escape(c[0])+'</b><br><small>'+html.escape(c[1])+'</small></td><td>'+html.escape(c[2])+'</td></tr>' for c in COMPONENTS)
    source_list = ''.join(f"<li>{html.escape(p)}</li>" for p in SOURCES.values())
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SSQA 项目图文说明</title><style>
@page{size:A4;margin:14mm 15mm 16mm}*{box-sizing:border-box}body{margin:0;color:#172c28;font:9.2pt/1.65 "Noto Sans CJK SC",sans-serif;-webkit-print-color-adjust:exact;print-color-adjust:exact}.page{break-after:page}.page:last-child{break-after:auto}.label{font:9pt Georgia,serif;letter-spacing:2px;color:#207663;border-bottom:1px solid #d4d9ce;padding-bottom:9mm}h1{font:700 29pt/1.3 "Noto Serif CJK SC",serif;margin:9mm 0 5mm}h2{font-size:20pt;margin:8mm 0 4mm}h3{font-size:11.5pt;margin:5mm 0 2mm}p{margin:2.5mm 0}.sub{color:#64716a;font-size:8.5pt}.status{background:#173c33;color:#f5f3eb;padding:5mm;margin:5mm 0}.status b{font-size:13pt}.stats{display:flex;border-block:1px solid #d4d9ce;margin:5mm 0}.stats div{flex:1;padding:3mm}.stats strong{display:block;font:700 17pt Georgia,serif}.stats span{font-size:8pt;color:#64716a}.diagram svg{width:100%;height:auto;display:block}table{width:100%;border-collapse:collapse;font-size:8.3pt;line-height:1.55}th,td{padding:2.5mm 2mm;border-bottom:1px solid #d4d9ce;text-align:left;vertical-align:top}th{background:#e7eddf;color:#526456;font-weight:500}small{font-size:7.6pt;color:#64716a}.components td:first-child{width:31%}.components td{padding-block:3mm}.note{border-left:3px solid #207663;padding:1mm 4mm;margin:5mm 0}.plot{width:100%;display:block;margin:4mm 0}.metrics{font-size:7.7pt}.metrics td,.metrics th{padding:2mm 1.7mm}.twocol{display:grid;grid-template-columns:1fr 1fr;gap:7mm}.twocol h3{margin-top:2mm}.sources{font:7.5pt/1.8 monospace;overflow-wrap:anywhere;padding-left:5mm}.next{border:1px dashed #879a86;padding:4mm;margin-top:5mm}.foot{font-size:8pt;color:#64716a;margin-top:4mm}</style><body>
<section class="page"><div class="label">SSQA / PROJECT BRIEF / 2026.10.15</div><h1>少传一点，依然找对。</h1><p>SSQA 研究图像和文字在带宽受限、随机衰落和丢包的链路中，怎样仍能完成图文检索：先把内容整理为离散的语义线索，再把有限比特优先用于有任务价值的信息和保护。</p><div class="status"><b>当前定位：已有实验支撑的语义传输仿真原型</b><p>语义编码—离散量化—重要度与保护分配—信道传输—接收检索已跑通。<br>跨模态索引修复、修复后的任务验收与回退，尚未接入。</p></div><div class="stats"><div><strong>1000 / 5000</strong><span>测试图 / 文字候选</span></div><div><strong>1002 / 1002</strong><span>主网格完成项，含 2 个参考</span></div><div><strong>4 种信道</strong><span>STOP 校准与冻结测试完成</span></div></div><div class="diagram">__SVG__</div><p class="sub">“语义单元”是模型学习的向量线索；“码本索引”是共享词典中的短编号；“保护”是给关键包发送更多副本。当前输出是检索排序，不重建原始图像或文本。</p></section>
<section class="page"><div class="label">SSQA / 组件与功能</div><h2>每个组件解决什么问题</h2><table class="components"><thead><tr><th>组件 / 当前状态</th><th>面向非项目成员的说明</th></tr></thead><tbody>__COMPONENTS__</tbody></table><div class="note"><b>传输成本怎样计算？</b><p>每个局部层：8 bit 索引 + 16 bit 包头 + 16 bit CRC = 40 bit/副本。全局锚点 16 级打为一个包，三份共 480 bit；另有 128 bit 可靠清单。8 个局部基础层共 320 bit，因此最低固定需求为 928 bit/对象。新增细节和追加副本继续占用总预算。</p></div></section>
<section class="page"><div class="label">SSQA / 效果证据</div><h2>相同预算下，策略确实有用</h2><p class="sub">主网格：5 预算 × 4 信道 × 5 策略 × 10 次信道采样，共 1000 组，加 2 个无信道参考。固定测试集 1000 图 / 5000 文本。Rsum 为六个 Recall@1/5/10 的总和，范围 0–600，越高越好，不是百分比正确率。</p><img class="plot" src="results.png" alt="四种信道下检索质量随预算变化的曲线"><h3>2048 bit/对象：重要度+保护 vs 均匀+保护</h3><table class="metrics"><thead><tr><th>SNR / 额外丢包</th><th>重要度 Rsum</th><th>均匀 Rsum</th><th>配对增益 [95% CI]</th><th>相对提升</th></tr></thead><tbody>__ROWS__</tbody></table><h3>3072 bit 上限：STOP 的质量与实际比特</h3><table class="metrics"><thead><tr><th>信道</th><th>无 STOP → STOP Rsum</th><th>实际平均 bit：无 STOP → STOP</th><th>节省</th></tr></thead><tbody>__STOPS__</tbody></table><p class="foot">比特按图/文对象均值等权平均，节省相对无 STOP 的实际用量。20 dB / 0% 的 STOP 主要改善动作取舍，2048 bit 档仍下降 0.270 Rsum。较差信道中重复保护收益明显；20 dB / 0% / 2048 bit 的局部保护增益仅 +0.032，区间跨零。置信区间只覆盖固定模型、固定数据下的信道随机性。</p></section>
<section class="page"><div class="label">SSQA / 当前边界与下一步</div><h2>已验证什么，还缺什么</h2><div class="twocol"><div><h3>已有实验支持</h3><p>在已完成的 20 个预算/信道条件下，重要度+保护的平均 Rsum 均高于均匀、注意力与随机分配。四种信道均完成 STOP 的验证集校准与冻结测试。</p><p>编码器融合 Rsum 473.52，高于全局分支 431.58。局部量化从 1 级 253.34 随前缀增加到 8 级 412.22，仍低于未量化局部 443.06，存在有损压缩代价。这些属于表示消融，不是同预算链路增益。</p></div><div><h3>尚不能据此宣称</h3><p>跨模态修复或任务验收有效；真实无线部署有效；多数据集泛化；领域最优。当前单元也未证明具有稳定的物体级语义身份。</p><p>仿真假设副本独立衰落与丢包、CRC 理想检错、控制清单和反馈可靠且计费。尚未验证具体 FEC 比特编解码或相关突发丢包；时延是估算值。</p></div></div><div class="next"><b>下一研究里程碑：跨模态修复与验收回退</b><p>定位缺失的 (模态, 单元, stage) → 用另一模态生成候选索引 → 依靠接收端可观测信息验收 → 失败则回退或重传。与无修复、仅保护、仅重传做同预算消融。本次仅提出建议，没有修改研究路线或训练实现。</p></div><h3>实验解释边界</h3><p>发送端重要度判断使用已知配对模态上下文；接收端只用收到表示。当前主要证据来自单一数据集与固定训练检查点，区间不包含训练种子或数据抽样差异，未做多重比较校正。测试集曾多次用于诊断设计，最终泛化应由新的独立留出集确认。</p><h3>核查与出处</h3><p>现有 59 项及新增 17 项路径与兼容测试均通过。四个模型文件的 SHA-256 与记录一致；当前评测入口已统一输出路径，部分源码指纹与原实验不同；仅路径改动通过精确指纹登记兼容。原多预算结果早于部分调度与报告改动，最新测试显式保存历史对照的复用来源，已核对复用对照一致性。</p><p>现行手册：26-9-22.pdf。2026-10-15 已完成输出清理归档；当前入口和路径索引见项目说明顶部及 artifacts/README.md。本报告依据已保存结果，本次未重训或重跑大型实验。</p><ul class="sources">__SOURCES__</ul><p class="foot">交互说明：index.html　完整文字与代码入口：README.md<br>原始提取与指纹：evidence.json　核查记录：verification.json</p></section></body></html>'''
    document = document.replace('</style>', '.page:nth-of-type(3) .plot{width:78%;margin:1mm auto}.page:nth-of-type(3) h2{margin:4mm 0 2mm}.page:nth-of-type(3) h3{margin:2.5mm 0 1mm}.page:nth-of-type(3) .metrics td,.page:nth-of-type(3) .metrics th{padding:1.2mm 1.5mm}.page:nth-of-type(3) .label{padding-bottom:5mm}</style>')
    for key, value in {'__SVG__': svg, '__COMPONENTS__': components, '__ROWS__': ''.join(rows), '__STOPS__': ''.join(stops), '__SOURCES__': source_list}.items():
        document = document.replace(key, value)
    (OUT / 'briefing_print.html').write_text(document)


if __name__ == '__main__':
    data = build_data()
    svg = architecture()
    markdown(data)
    plots(data)
    webpage(data, svg)
    print_briefing(data, svg)
    print('Built', OUT)
