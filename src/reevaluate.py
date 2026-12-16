"""Re-compute metrics from saved per-sample outputs (no model needed) and regenerate the summary.

Adds the review-requested statistics: coverage / selective accuracy, per-class P/R, confusion matrices,
paired McNemar tests (G1 vs G4 single-turn, G1 vs G3, ...), explicit separation of the two G4 modes,
and a speaker-independence check of the data split.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import project_path  # noqa: E402

GROUP_LABELS = {"G1": "G1 单轮直出", "G2": "G2 自纠正(末答)", "G3": "G3 门控+仲裁", "G4": "G4 DPO后单轮(Q-only)",
                "G4_two_round": "G4 DPO后两轮(末答)", "G3prime": "G3′ 纯仲裁(无门控)",
                "G3_jaccard": "G3 门控(Jaccard,旧)", "G1frames": "G1 文本+单帧视觉",
                "G4sft": "G4 SFT 单轮", "G4dpo_nobos": "G4 DPO 单轮(no_bos)"}
PAIRED_ORDER = ("G4", "G4_two_round", "G3", "G3prime", "G1frames", "G2")


def group_of(fn, meta):
    """Derive a display label from the file name (ablation / seed variants share meta group 'G4')."""
    import re
    if fn.startswith("G4sft"):
        return "G4sft"
    if "nobos" in fn:
        return "G4dpo_nobos"
    if fn.startswith("G1frames"):
        return "G1frames"
    if "G2mode" in fn:
        return "G4_two_round"
    if fn.startswith("G3_jaccard"):
        return "G3_jaccard"
    m = re.match(r"G3_([a-z_]+)_test", fn)
    if m:
        return f"G3 消融:{m.group(1)}"
    m = re.match(r"G4_seed(\d+)_", fn)
    if m:
        return f"G4 seed{m.group(1)}"
    m = re.match(r"G4_([A-Za-z_]+)_test", fn)
    if m:
        return f"G4 消融:{m.group(1)}"
    return meta.get("group", fn)


def reevaluate_all(outputs_dir=None):
    import scl
    outdir = project_path(outputs_dir or "logs/outputs")
    finals, rows = {}, []
    for fn in sorted(os.listdir(outdir)):
        if fn.endswith(".metrics.json") or not fn.endswith(".json"):
            continue
        mpath = os.path.join(outdir, fn.replace(".json", ".metrics.json"))
        meta = json.load(open(mpath, encoding="utf-8")) if os.path.exists(mpath) else {}
        outputs = json.load(open(os.path.join(outdir, fn), encoding="utf-8"))
        raw = scl.evaluate_outputs(outputs, calibrated=False)
        cal = None
        if meta.get("T", 1.0) != 1.0:
            scl.apply_temperature(outputs, meta["T"])
            cal = scl.evaluate_outputs(outputs, calibrated=True)
        meta.update(metrics_raw=raw, metrics_calibrated=cal)
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        g = group_of(fn, meta)
        y = np.array([o["gold"] for o in outputs])
        p = np.array([o["final"] for o in outputs])
        if meta.get("split") == "test":
            finals[g] = (y, p)
        rows.append((g, meta.get("split", "?"), raw, cal, meta.get("T", 1.0)))
    return rows, finals


def speaker_check(cfg):
    from data import load_mosi
    splits = load_mosi(cfg["data"]["mosi_pkl"])
    vids = {s: {r["video_id"] for r in recs} for s, recs in splits.items()}
    lines = []
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        lines.append(f"{a}/{b} 视频重叠 {len(vids[a] & vids[b])}（{len(vids[a])} / {len(vids[b])} 个视频）")
    return lines


def paired_tests(finals):
    import metrics as M
    lines = []
    if "G1" not in finals:
        return lines
    y, p1 = finals["G1"]
    for g in PAIRED_ORDER + tuple(k for k in finals if k.startswith(("G4 消融", "G4 seed", "G3 消融"))):
        if g not in finals:
            continue
        _, p2 = finals[g]
        r = M.mcnemar_test(p1 == y, p2 == y)
        lines.append(f"McNemar G1 vs {GROUP_LABELS.get(g, g)}: 仅G1对={r['n01']} 仅{g}对={r['n10']} p={r['p_value']:.2e}")
    return lines


def write_summary(cfg=None, extra_lines=(), outputs_dir=None, summary_path=None):
    rows, finals = reevaluate_all(outputs_dir)
    # phase-0 report: next to the outputs (dated run dir) first, then the legacy location
    p0 = None
    for cand in ([os.path.join(project_path(outputs_dir or "logs/outputs"), os.pardir, "baseline", "phase0_report.json")]
                 if outputs_dir else []) + [project_path("logs/baseline/phase0_report.json")]:
        if os.path.exists(cand):
            p0 = cand
            break
    data_path = str(((cfg or {}).get("data") or {}).get("mosi_pkl", "")).lower()
    ds_name = "MOSEI" if "mosei" in data_path else "MOSI"
    lines = [f"# MSA-SCL 实验汇总（{ds_name}，说话人独立划分；所有组相同样本与提示词）", "",
             "| 组 | 划分 | Acc | Macro-F1 | 二分类Acc | 覆盖率 | 选择性Acc | ECE(校准后) | T1/T2/T3/T4 | 决策分布 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for g, split, m, mc, T in rows:
        mc = mc or m
        t = m.get("types")
        types = f"{t['T1']}/{t['T2']}/{t['T3']}/{t['T4']}" if t else "-"
        dec = m.get("decisions")
        dec = ", ".join(f"{k}={v}" for k, v in dec.items()) if dec else "-"
        lines.append(f"| {GROUP_LABELS.get(g, g)} | {split} | {m['acc']:.4f} | {m['macro_f1']:.4f} | "
                     f"{m.get('binary_acc_nonneutral') or 0:.4f} | {m['coverage']:.3f} | "
                     f"{m['selective_acc']:.4f} | {mc.get('ece', float('nan')):.4f} | {types} | {dec} |")
    lines += ["", "## 配对显著性检验（test，McNemar 精确检验）"] + [f"- {s}" for s in paired_tests(finals)]
    # multi-seed stability of G4 (single-turn)
    seeds = sorted(g for g in finals if g.startswith("G4 seed") or g == "G4")
    if len(seeds) > 1:
        accs = [float((finals[g][1] == finals[g][0]).mean()) for g in seeds]
        lines += ["", f"## 多 seed 稳定性（G4 单轮，{len(seeds)} 个 seed）",
                  f"- Acc 均值 {np.mean(accs):.4f} ± {np.std(accs):.4f}（{', '.join(f'{a:.4f}' for a in accs)}）"]
    if p0:
        rep = json.load(open(p0, encoding="utf-8"))
        lines += ["", f"## 阶段0 基线（{p0}）"]
        for seed, mm in rep["per_seed"].items():
            c = mm["test_calibrated"]
            lines.append(f"- seed{seed}: test acc {c['acc']:.4f} / Macro-F1 {c['macro_f1']:.4f} / ECE {c['ece']:.4f}（温度 T={mm['T']:.2f}）")
    lines += ["", "## 各类精确率/召回率（test，拒答样本已排除）"]
    for g, split, m, _, _ in rows:
        if split == "test" and m.get("per_class"):
            pc = m["per_class"]
            lines.append(f"- {GROUP_LABELS.get(g, g)}: " + "; ".join(
                f"{c} P={v['precision']:.2f} R={v['recall']:.2f} (n={v['support']})" for c, v in pc.items()))
    lines += ["", "## 数据划分与口径"] + [f"- {s}" for s in extra_lines]
    text = "\n".join(lines) + "\n"
    with open(project_path(summary_path or "logs/summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return text


def main():
    from utils import load_config
    cfg = load_config()
    extra = speaker_check(cfg) + [
        "标签映射：regression<0→Negative，=0→Neutral，>0→Positive（与 pkl 中 classification_labels 一致率 1.000）。",
        "T1–T4 按正确性定义（T4=两轮均错）。公式 T4/(T1+T4) 是“两轮一致时错误率”的上界：T4 还包含两轮错在不同类别、"
        "标签并不一致的样本，因此经验值 ≤ 公式值（G2：0.284 ≤ 0.372）。阶段0 的 0.277/0.278 是 MC-dropout 复答的独立统计，与 G2 无关。",
        "温度缩放与门控阈值仅在 valid 上拟合，test 只做评估；偏好对只来自训练集（G2_train）。",
        "随机种子：推理与 DPO 均为 seed=0（set_seed）。ECE 使用 15 个分箱。",
    ]
    write_summary(cfg, extra)


if __name__ == "__main__":
    main()
