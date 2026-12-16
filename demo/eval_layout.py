"""Evaluate an existing LoRA adapter (or the base model) under a chosen token layout at inference time.

Why this exists (CORRECTED 2026-12-15): TRL 0.19 DPO actually tokenizes the prompt with
add_special_tokens=False, i.e. "[prompt] answer [EOS]" (no BOS, no EOS after the prompt), while
standard inference uses "[BOS] prompt". The "dpo" layout below ([BOS] prompt [EOS] answer) is NOT the
TRL layout; it is a test-time perturbation. Use this script only for the historical 2026-12-13
comparison. The true matched layout is now available in run_inference.py --layout no_bos.

    --layout dpo      append the end-of-sequence token between prompt and answer: the model sees at inference
                      exactly what it saw in training (use for the DPO adapter and for SFT adapters trained with
                      `sft_control.py --layout dpo`)
    --layout standard the usual inference of this project; use only to check that this script reproduces it

The answer is read exactly as in src/llava.py (generated text, label token probabilities as fallback), so the
result is comparable with G4 / G4sft files. No calibration is applied (accuracy does not depend on it).

Exploratory code: lives in demo/, uses the modules in src/ unchanged, and writes to
runs/YYYY-MM-DD/HHMMSS_demo_<name>/ (stage "demo").

Usage (project root):
    python demo/eval_layout.py --config configs/mosi_binary_neg.json \
        --adapter runs/2026-12-10/144426_train_bin_neg/dpo_adapter --layout dpo --name dpo_matched \
        --ref DPO_usual=runs/2026-12-10/153100_test_bin_neg/outputs/G4_test.json

    --adapter ""            evaluate the base model without any adapter
    --ref NAME=PATH         per-sample output json to compare with by a paired McNemar test (repeatable)
    --limit 32              small smoke test
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)


@torch.no_grad()
def generate_batch_layout(model, proc, prompts, max_new_tokens, layout):
    """Same as llava.generate_batch, optionally with an EOS token inserted after every prompt."""
    tok = proc.tokenizer
    enc = proc(text=prompts, return_tensors="pt", padding=True)
    if layout == "dpo":
        ids, am = enc["input_ids"], enc["attention_mask"]
        width = ids.shape[1] + 1
        rows_ids, rows_am = [], []
        for i in range(ids.shape[0]):
            keep = ids[i][am[i].bool()]
            npad = width - keep.numel() - 1
            pads = torch.full((npad,), tok.pad_token_id, dtype=ids.dtype, device=ids.device)
            zeros = torch.zeros(npad, dtype=am.dtype, device=am.device)
            new = torch.cat([keep, torch.tensor([tok.eos_token_id], device=ids.device)])
            ones = torch.ones(new.numel(), dtype=am.dtype, device=am.device)
            if tok.padding_side == "left":
                rows_ids.append(torch.cat([pads, new])), rows_am.append(torch.cat([zeros, ones]))
            else:
                rows_ids.append(torch.cat([new, pads])), rows_am.append(torch.cat([ones, zeros]))
        enc["input_ids"], enc["attention_mask"] = torch.stack(rows_ids), torch.stack(rows_am)
    inputs = enc.to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    seqs = out.sequences[:, inputs["input_ids"].shape[1]:]
    texts = proc.tokenizer.batch_decode(seqs, skip_special_tokens=True)
    return texts, out.scores[0].float()


def mcnemar(first, second):
    from scipy.stats import binomtest
    a, b = int(np.sum(first & ~second)), int(np.sum(~first & second))
    return dict(only_first_right=a, only_second_right=b, p_value=float(binomtest(a, a + b, 0.5).pvalue) if a + b else 1.0)


def main():
    from utils import load_config, load_json, save_json, set_seed, peak_mem_gb, Timer
    from runlog import Run

    ap = argparse.ArgumentParser(description="按指定的输入拼接方式评测已有 adapter")
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter", default="", help="adapter 目录；留空表示不加载 adapter（基座模型）")
    ap.add_argument("--layout", required=True, choices=["standard", "dpo"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", default=None)
    ap.add_argument("--limit", type=int, default=None, help="最多使用的样本数（仅用于冒烟测试）")
    ap.add_argument("--ref", action="append", default=[], help="NAME=逐样本输出 json，用于配对比较；可重复")
    a = ap.parse_args()

    cfg = load_config(a.config)
    for k in ("hf_home", "hf_endpoint"):
        if cfg["model"].get(k):
            os.environ.setdefault("HF_HOME" if k == "hf_home" else "HF_ENDPOINT", cfg["model"][k])
    set_seed(0)
    from data import load_mosi, BINARY_TASKS
    from llava import load_llava, build_prompt_for, parse_label, parse_label_binary, _label_token_ids, score_labels
    records = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))[a.split]
    if a.limit:
        records = records[: a.limit]
    names = cfg["data"]["label_names"]
    binary_task = cfg["data"].get("binary_task")
    aliases = BINARY_TASKS[binary_task][2] if binary_task else {}
    tag = os.path.basename(os.path.normpath(a.adapter)) if a.adapter else "base"
    run = Run("demo", a.name or f"eval_{tag}_{a.layout}", cfg, a)
    print(f"[eval] adapter={a.adapter or '(base model)'} layout={a.layout} split={a.split} n={len(records)}", flush=True)

    model, proc = load_llava(cfg, adapter_dir=a.adapter or None)
    label_ids = _label_token_ids(proc, names)
    bs, max_new = cfg["inference"]["batch_size"], cfg["inference"]["max_new_tokens"]
    outputs, t0, t_last = [], time.time(), time.time()
    with Timer(f"eval {tag} layout={a.layout} on {a.split} (n={len(records)})"):
        for s in range(0, len(records), bs):
            chunk = records[s:s + bs]
            prompts = [build_prompt_for(r, cfg, "answer") for r in chunk]
            texts, first = generate_batch_layout(model, proc, prompts, max_new, a.layout)
            scores = score_labels(first, label_ids)
            for r, t, (li, cf, probs) in zip(chunk, texts, scores):
                parsed = parse_label_binary(t, names, aliases) if binary_task else parse_label(t, names)
                lab = li if parsed is None else parsed
                outputs.append(dict(id=r["id"], gold=r["label"], gold_name=r["label_name"], text=r["text"],
                                    ann_agreement=r["ann_agreement"],
                                    I=dict(label=lab, label_name=names[lab], conf=cf, probs=probs, label_by_token=li,
                                           label_source="text" if parsed is not None else "token", text=t.strip(),
                                           image=False),
                                    turns=1, final=lab, decision="single_turn", final_conf=cf))
            if s == 0:
                print(f"[eval] sample output: {texts[0][:120]!r} -> label {outputs[0]['final']} ({names[outputs[0]['final']]})",
                      flush=True)
            now = time.time()
            if s + bs >= len(records) or now - t_last >= 60:
                done = len(outputs)
                print(f"[eval] {done}/{len(records)} ({100.0 * done / len(records):.1f}%) {(now - t0) / done:.2f}s/sample "
                      f"remaining {(len(records) - done) * (now - t0) / done / 60:.1f}min", flush=True)
                t_last = now
    out_json = run.path("outputs", f"eval_{tag}_{a.layout}_{a.split}.json")
    save_json(outputs, out_json)

    y = np.array([o["gold"] for o in outputs])
    p = np.array([o["final"] for o in outputs])
    correct = y == p
    f1s, per_class = [], {}
    for c, n in enumerate(names):
        tp = int(np.sum((p == c) & (y == c)))
        fp, fn = int(np.sum((p == c) & (y != c))), int(np.sum((p != c) & (y == c)))
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        per_class[n] = dict(precision=prec, recall=rec, f1=2 * prec * rec / max(1e-12, prec + rec))
        f1s.append(per_class[n]["f1"])
    metrics = dict(n=int(len(y)), acc=float(correct.mean()), macro_f1=float(np.mean(f1s)),
                   balanced_acc=float(np.mean([v["recall"] for v in per_class.values()])),
                   pred_counts={names[c]: int(np.sum(p == c)) for c in range(len(names))},
                   gold_counts={names[c]: int(np.sum(y == c)) for c in range(len(names))})
    print(f"\n[eval] adapter={tag} layout={a.layout}: acc={metrics['acc']:.4f} macroF1={metrics['macro_f1']:.4f} "
          f"balanced acc={metrics['balanced_acc']:.4f} peak GPU mem = {peak_mem_gb():.2f} GB", flush=True)
    lines = [f"# 按训练时的输入拼接方式评测：{tag}", "",
             f"- adapter：`{a.adapter or '(基座模型)'}`",
             f"- 评测时的拼接方式：{a.layout}（{'提问后加结束符，与 DPO 训练时一致' if a.layout == 'dpo' else '与本项目通常的推理一致'}）",
             f"- 样本：{a.split}，{metrics['n']} 条", "",
             "| 指标 | 数值 |", "|---|---|",
             f"| Acc | {metrics['acc']:.4f} |", f"| Macro-F1 | {metrics['macro_f1']:.4f} |",
             f"| 平衡准确率 | {metrics['balanced_acc']:.4f} |",
             f"| 各类召回率 | " + "，".join(f"{n} {per_class[n]['recall']:.3f}" for n in names) + " |",
             f"| 预测分布 | " + "，".join(f"{k} {v}" for k, v in metrics["pred_counts"].items()) + " |",
             f"| 实际分布 | " + "，".join(f"{k} {v}" for k, v in metrics["gold_counts"].items()) + " |"]
    comparisons = {}
    for spec in a.ref:
        label, path = spec.split("=", 1)
        by_id = {o["id"]: o for o in load_json(os.path.join(ROOT, path))}
        if not all(o["id"] in by_id for o in outputs):
            print(f"[eval] 跳过比较 {label}：{path} 的样本与本评测不一致", flush=True)
            continue
        other = np.array([by_id[o["id"]]["final"] == o["gold"] for o in outputs])
        comparisons[label] = dict(acc=float(other.mean()), **mcnemar(correct, other))
    if comparisons:
        lines += ["", "| 配对比较（McNemar 精确检验） | 对方 Acc | 仅本评测对 | 仅对方对 | p |", "|---|---|---|---|---|"]
        for label, m in comparisons.items():
            lines.append(f"| 本评测对 {label} | {m['acc']:.4f} | {m['only_first_right']} | {m['only_second_right']} | "
                         f"{m['p_value']:.3g} |")
        metrics.update({f"ref_{k}_acc": v["acc"] for k, v in comparisons.items()})
        metrics.update({f"p_vs_{k}": v["p_value"] for k, v in comparisons.items()})
    with open(run.path("summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines), flush=True)
    run.finish(metrics, "ok")


if __name__ == "__main__":
    main()
