"""Control experiment: is the G4 gain specific to DPO on self-correction pairs, or does plain supervised
fine-tuning on the same labelled statements give the same result?

Every preference pair of the DPO run (G4) contains the correct label as its chosen answer and the model's own
wrong label as its rejected answer, and the training prompt contains no critique. DPO on these pairs may
therefore mostly teach the labels of the training statements. This script trains a LoRA adapter with plain
supervised fine-tuning (SFT) and evaluates it exactly like G4:

    --source pairs (default): the chosen answers of exactly the pairs the DPO run used (same statements,
                              same prompts, same base model / quantisation / LoRA / epochs)
    --source all           : every training statement with its gold label word

The result is compared with G4 (DPO) and G1 (no training) of the reference test run by paired McNemar tests.

Exploratory code: it lives in demo/, uses the modules in src/ unchanged, and writes to
runs/YYYY-MM-DD/HHMMSS_demo_<name>/ (stage "demo"; it never becomes the "latest training run").

Usage (project root):
    python demo/sft_control.py --config configs/mosi_binary_neg.json \
        --train_run runs/2026-12-10/144426_train_bin_neg --ref_test runs/2026-12-10/153100_test_bin_neg

    options: --lr 1e-4 | --epochs 3 | --source all | --layout standard|dpo | --seed 1 | --name my_run
             --max_pairs 16 --limit 32        (small smoke test)
"""
import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)


def call(script, *extra):
    """Run a src/ script and forward its console output line by line (also lands in log.txt)."""
    cmd = [sys.executable, "-u", os.path.join(SRC, script), *map(str, extra)]
    print("\n>>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", bufsize=1,
                         env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    return p.wait()


def mcnemar(first, second):
    """Exact McNemar test on two boolean correctness vectors."""
    from scipy.stats import binomtest
    only_first = int(np.sum(first & ~second))
    only_second = int(np.sum(~first & second))
    p = binomtest(only_first, only_first + only_second, 0.5).pvalue if only_first + only_second else 1.0
    return dict(only_first_right=only_first, only_second_right=only_second, p_value=float(p))


def main():
    from utils import load_config, load_json, save_json, set_seed, Timer, peak_mem_gb, project_path
    from runlog import Run, setting_mismatches

    ap = argparse.ArgumentParser(description="SFT 对照实验：普通监督微调 vs DPO", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--train_run", required=True, help="训练运行目录（读取其中的 DPO 偏好对与校准集）")
    ap.add_argument("--ref_test", required=True, help="同一训练对应的测试运行目录（取 G1 与 G4 的逐样本结果作比较）")
    ap.add_argument("--name", default=None)
    ap.add_argument("--source", default="pairs", choices=["pairs", "all"],
                    help="pairs: DPO 用过的那些语句及其被选中的答案；all: 全部训练语句及正确标签")
    ap.add_argument("--layout", default="standard", choices=["standard", "dpo"],
                    help="standard: [BOS] 提问 答案 [EOS]，与推理一致，也是 2026-12-15 之后 DPO 训练使用的布局；"
                         "dpo: [BOS] 提问 [EOS] 答案 [EOS]，仅用于复现 2026-12-13 的对照（TRL 0.19 实际并未这样训练）")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=None, help="默认取配置中的 dpo.epochs")
    ap.add_argument("--grad_accum", type=int, default=None, help="默认取配置中的 dpo.grad_accum")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_pairs", type=int, default=None, help="最多使用的训练语句数（仅用于冒烟测试）")
    ap.add_argument("--limit", type=int, default=None, help="测试集最多使用的样本数（仅用于冒烟测试）")
    ap.add_argument("--no_eval", action="store_true", help="只训练，不在测试集上评估")
    a = ap.parse_args()

    cfg = load_config(a.config)
    for k in ("hf_home", "hf_endpoint"):
        if cfg["model"].get(k):
            os.environ.setdefault("HF_HOME" if k == "hf_home" else "HF_ENDPOINT", cfg["model"][k])
    set_seed(a.seed)
    tr, te = os.path.abspath(a.train_run), os.path.abspath(a.ref_test)
    bad = setting_mismatches(cfg, tr) + setting_mismatches(cfg, te)
    if bad:
        sys.exit("[sft] 已停止：配置与训练 / 测试运行目录的设置不一致。差异：" + "; ".join(bad))
    d = cfg["dpo"]
    epochs, accum = (a.epochs or d["epochs"]), (a.grad_accum or d["grad_accum"])
    run = Run("demo", a.name or f"sft_{a.source}_{a.layout}_lr{a.lr:g}", cfg, a)

    # ---------------- training rows ----------------
    from data import load_mosi
    from llava import build_prompt_for, parse_label, parse_label_binary
    names = cfg["data"]["label_names"]
    binary_task = cfg["data"].get("binary_task")
    records = load_mosi(cfg["data"]["mosi_pkl"], binary_task=binary_task)["train"]
    rec_by_id = {r["id"]: r for r in records}
    if a.source == "pairs":
        info = load_json(os.path.join(tr, "dpo_adapter", "pairs.json"))
        rows = [dict(id=p["id"], type=p["type"], prompt=p["prompt"], target=p["chosen"]) for p in info["pairs"]]
        # document the fact this control is built on: every chosen answer carries the gold label
        aliases = {}
        if binary_task:
            from data import BINARY_TASKS
            aliases = BINARY_TASKS[binary_task][2]
        n_gold = 0
        for r in rows:
            lab = (parse_label_binary(r["target"], names, aliases) if binary_task else parse_label(r["target"], names))
            n_gold += int(lab is not None and lab == rec_by_id[r["id"]]["label"])
        print(f"[sft] DPO 偏好对 {len(rows)} 对，其中被选中的答案与正确标签一致的: {n_gold}")
    else:
        rows = [dict(id=r["id"], type="gold", prompt=build_prompt_for(r, cfg, "answer"), target=names[r["label"]])
                for r in records]
    if a.max_pairs:
        rows = rows[: a.max_pairs]
    print(f"[sft] source={a.source} layout={a.layout} rows={len(rows)} lr={a.lr:g} epochs={epochs} "
          f"grad_accum={accum} seed={a.seed}", flush=True)
    if not rows:
        sys.exit("[sft] no training rows")

    # ---------------- supervised fine-tuning ----------------
    from llava import load_llava
    model, proc = load_llava(cfg, for_training=True)
    tok = proc.tokenizer
    bos, eos = tok.bos_token_id, tok.eos_token_id
    max_prompt, max_len = d["max_prompt_length"], d["max_length"]

    def encode(row):
        p = tok(row["prompt"], add_special_tokens=False)["input_ids"]
        t = tok(row["target"], add_special_tokens=False)["input_ids"]
        if a.layout == "dpo":  # legacy experimental layout, not what TRL 0.19 actually used
            head = [bos] + p[-max_prompt:] + [eos]
            t = t[: max_len - max_prompt]
        else:  # the layout the model sees at inference time
            head = [bos] + p
        t = t + [eos]
        return head + t, [-100] * len(head) + t

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    n, n_epochs = len(rows), math.ceil(epochs)
    total = max(1, math.ceil(n * epochs / accum))
    warmup = max(1, int(0.05 * total))  # same schedule shape as the DPO run: linear decay, 5% warm-up
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warmup if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    rng = np.random.default_rng(a.seed)
    model.train()
    hist, steps, t0 = [], 0, time.time()
    with Timer("SFT training"):
        seen = 0
        for ep in range(n_epochs):
            order = rng.permutation(n)
            if epochs < ep + 1:  # fractional number of epochs: shorter last pass
                order = order[: int(round(n * (epochs - ep)))]
            for k, i in enumerate(order):
                ids, labels = encode(rows[i])
                x = dict(input_ids=torch.tensor([ids], device=model.device),
                         attention_mask=torch.ones((1, len(ids)), dtype=torch.long, device=model.device),
                         labels=torch.tensor([labels], device=model.device))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**x).loss
                (loss / accum).backward()
                seen += 1
                hist.append(float(loss))
                if seen % accum == 0 or (ep == n_epochs - 1 and k == len(order) - 1):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    steps += 1
                    if steps % 20 == 0 or steps == total:
                        el = time.time() - t0
                        print(f"[sft] step {steps}/{total} loss={np.mean(hist[-40 * accum:]):.4f} "
                              f"lr={sched.get_last_lr()[0]:.2e} elapsed {el / 60:.1f}min "
                              f"remaining {el / steps * (total - steps) / 60:.1f}min", flush=True)
    adapter = run.path("sft_adapter")
    model.eval()
    model.save_pretrained(project_path(adapter))
    proc.save_pretrained(project_path(adapter))
    save_json(dict(source=a.source, layout=a.layout, rows=n, lr=a.lr, epochs=epochs, grad_accum=accum, seed=a.seed,
                   trainable_parameters=sum(p.numel() for p in params), steps=steps,
                   loss_first=float(np.mean(hist[: accum])), loss_last=float(np.mean(hist[-accum:])),
                   peak_mem_gb=peak_mem_gb(), lora_config=cfg["lora"], args=vars(a)),
              run.path("sft_log.json"))
    print(f"[sft] saved adapter -> {adapter}; loss {np.mean(hist[:accum]):.4f} -> {np.mean(hist[-accum:]):.4f}; "
          f"peak GPU mem = {peak_mem_gb():.2f} GB", flush=True)
    del model, opt, params
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- evaluation, exactly like G4 ----------------
    metrics, failures = dict(sft_rows=n, sft_lr=a.lr, sft_epochs=epochs), []
    out_json = run.path("outputs", "G4sft_test.json")
    if not a.no_eval:
        calib = os.path.join(tr, "outputs", "G1_valid.json")
        lim = ["--limit", a.limit] if a.limit else []
        rc = call("run_inference.py", "--config", os.path.abspath(a.config), "--group", "G1", "--split", "test",
                  "--adapter", adapter, "--out", out_json, *(["--calib_from", calib] if os.path.exists(calib) else []), *lim)
        mpath = out_json.replace(".json", ".metrics.json")
        if rc != 0 or not os.path.exists(mpath):
            failures.append("eval")
        else:
            sm = load_json(mpath).get("metrics_raw", {})
            metrics["G4sft_acc"], metrics["G4sft_f1"] = sm.get("acc"), sm.get("macro_f1")
            sft = load_json(out_json)
            ids = [o["id"] for o in sft]
            ref = {}
            for g, f in (("G1", "G1_test.json"), ("G4dpo", "G4_test.json")):
                p = os.path.join(te, "outputs", f)
                if os.path.exists(p):
                    by_id = {o["id"]: o for o in load_json(p)}
                    if all(i in by_id for i in ids):
                        ref[g] = np.array([by_id[i]["final"] == by_id[i]["gold"] for i in ids])
            c = {"G4sft": np.array([o["final"] == o["gold"] for o in sft]), **ref}
            acc = {k: float(v.mean()) for k, v in c.items()}
            metrics.update({f"{k}_acc": acc[k] for k in c})
            compare = dict(n=len(ids), acc=acc, label_names=names,
                           mcnemar_sft_vs_dpo=mcnemar(c["G4sft"], c["G4dpo"]) if "G4dpo" in c else None,
                           mcnemar_sft_vs_g1=mcnemar(c["G4sft"], c["G1"]) if "G1" in c else None,
                           mcnemar_dpo_vs_g1=mcnemar(c["G4dpo"], c["G1"]) if "G4dpo" in c and "G1" in c else None)
            save_json(compare, run.path("compare.json"))
            label = {"G1": "G1 未训练", "G4dpo": "G4 DPO", "G4sft": "SFT（本实验）"}
            lines = [f"# 对照实验：普通监督微调（SFT）对比 DPO", "",
                     f"数据来源：{a.source}；拼接方式：{a.layout}；学习率 {a.lr:g}；训练轮数 {epochs}；训练语句数 {n}；"
                     f"测试样本数 {len(ids)}；训练运行目录 {tr}", "",
                     "| 模型 | Acc |", "|---|---|"]
            lines += [f"| {label[k]} | {acc[k]:.4f} |" for k in ("G1", "G4dpo", "G4sft") if k in acc]
            lines += ["", "| 比较 | 仅前者对 | 仅后者对 | McNemar p |", "|---|---|---|---|"]
            for key, text in (("mcnemar_sft_vs_dpo", "SFT 对 DPO"), ("mcnemar_sft_vs_g1", "SFT 对 G1"),
                             ("mcnemar_dpo_vs_g1", "DPO 对 G1")):
                if compare[key]:
                    m = compare[key]
                    lines.append(f"| {text} | {m['only_first_right']} | {m['only_second_right']} | {m['p_value']:.3g} |")
            with open(run.path("summary.md"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            print("\n" + "\n".join(lines), flush=True)
    run.finish(metrics, "ok" if not failures else "failed")
    if failures:
        print("[sft] 失败步骤:", failures)


if __name__ == "__main__":
    main()
