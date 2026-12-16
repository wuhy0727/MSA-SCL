"""一键消融：门控/仲裁的在线消融 + DPO 偏好构造消融，每组结果与 G1 做配对检验。

用法（在项目根目录）:
    python ablation.py                               # 全部消融（DPO 消融每组约 12 分钟训练 + 1 分钟评估）
    python ablation.py --only no_clt random_preference
    python ablation.py --only no_jaccard no_arbitration   # 仅在线消融（每组约 5 分钟）
    python ablation.py --train_run <训练目录> --test_run <测试目录> --name exp2

依赖：train.py（训练集两轮输出、阶段0 仲裁模型、校准集）；G1 配对基线优先取自最近一次 test.py。
所有数据按日期保存: runs/YYYY-MM-DD/HHMMSS_ablation[_<name>]/。
"""
import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

ONLINE = ["no_confidence", "no_arbitration"]          # G3 在线消融（无需训练）；证据门控已移除
DPO = ["invert_preference", "random_preference", "no_clt", "q_plus_i"]  # 需要重新 DPO 训练；标注加权已移除


def call(script, *extra):
    """Run a src/ script and forward its console output line by line, so that it also lands in log.txt."""
    cmd = [sys.executable, "-u", os.path.join(SRC, script), *map(str, extra)]
    print("\n>>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", bufsize=1, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    return p.wait()


def main():
    from utils import load_config, load_json, project_path
    from runlog import Run, latest_run, setting_mismatches

    ap = argparse.ArgumentParser(description="MSA-SCL 一键消融", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", nargs="+", default=ONLINE + DPO, choices=ONLINE + DPO, help="只运行这些消融")
    ap.add_argument("--train_run", default=None, help="训练运行目录（默认最近一次 train.py）")
    ap.add_argument("--test_run", default=None, help="测试运行目录（取 G1 作为配对基线，默认最近一次 test.py）")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tr = a.train_run or latest_run("train")
    te = a.test_run or latest_run("test")
    tr = os.path.abspath(tr) if tr else tr  # --train_run / --test_run may be relative to the project root
    te = os.path.abspath(te) if te else te
    pairs = None
    for p in ([os.path.join(tr, "outputs", "G2_train.json")] if tr else []) + [project_path("logs/outputs/G2_train.json")]:
        if os.path.exists(p):
            pairs = p
            break
    ckpt = None
    for c in ([os.path.join(tr, "baseline", "seed0.pt")] if tr else []) + [project_path("logs/baseline/seed0.pt")]:
        if os.path.exists(c):
            ckpt = c
            break
    calib = None
    for c in ([os.path.join(tr, "outputs", "G1_valid.json")] if tr else []) + [project_path("logs/outputs/G1_valid.json")]:
        if os.path.exists(c):
            calib = c
            break
    print(f"[ablation] 训练目录: {tr}\n[ablation] 偏好对来源: {pairs}\n[ablation] 仲裁模型: {ckpt}\n[ablation] 校准集: {calib}")
    bad = setting_mismatches(cfg, tr)
    if bad:
        sys.exit("[ablation] 已停止：消融配置与训练模型的设置不一致（数据集或标签口径不同），结果会无意义。\n"
                 "          请用 --train_run 指定与本次消融同口径的训练目录。差异：" + "; ".join(bad))

    run = Run("ablation", a.name, cfg, a)
    outputs = run.path("outputs")
    os.makedirs(outputs, exist_ok=True)
    lim = ["--limit", a.limit] if a.limit else []
    carg = ["--config", os.path.abspath(a.config)] if a.config else []  # absolute path: children run with cwd=src
    cal = ["--calib_from", calib] if calib else []
    arb = ["--arbiter_ckpt", ckpt] if ckpt else []
    # bring G1 of the referenced test run into this run so paired McNemar tests can be computed
    g1_src = os.path.join(te, "outputs", "G1_test.json") if te else None
    if g1_src and os.path.exists(g1_src):
        for f in (g1_src, g1_src.replace(".json", ".metrics.json")):
            if os.path.exists(f):
                shutil.copy2(f, os.path.join(outputs, os.path.basename(f)))
        print(f"[ablation] 已复制 G1 配对基线: {g1_src}")
    else:
        print("[ablation] 未找到 G1 测试结果，汇总中不做配对检验（请先运行 test.py）")

    metrics, failures = {}, []
    for ab in [x for x in a.only if x in ONLINE]:
        out = os.path.join(outputs, f"G3_{ab}_test.json")
        if call("run_inference.py", *carg, "--group", "G3", "--split", "test", "--ablations", ab, *arb, *lim, *cal, "--out", out) != 0:
            failures.append(ab)
            continue
        mp = out.replace(".json", ".metrics.json")
        if os.path.exists(mp):
            m = load_json(mp).get("metrics_raw", {})
            metrics[f"G3_{ab}_acc"], metrics[f"G3_{ab}_f1"] = m.get("acc"), m.get("macro_f1")
    for ab in [x for x in a.only if x in DPO]:
        if not pairs:
            print("[ablation] 缺少训练集两轮输出，跳过 DPO 消融；请先运行 train.py")
            break
        extra = ["--prompt_mode", "Q_plus_I"] if ab == "q_plus_i" else ["--ablations", ab]
        out_dir = run.path(f"dpo_adapter_{ab}")
        if call("train_dpo.py", *carg, "--pairs_from", pairs, "--out", out_dir, "--seed", 0, *extra) != 0:
            failures.append(ab)
            continue
        out = os.path.join(outputs, f"G4_{ab}_test.json")
        if call("run_inference.py", *carg, "--group", "G1", "--split", "test", "--adapter", out_dir, *lim, *cal, "--out", out) != 0:
            failures.append(ab)
            continue
        mp = out.replace(".json", ".metrics.json")
        if os.path.exists(mp):
            m = load_json(mp).get("metrics_raw", {})
            metrics[f"G4_{ab}_acc"], metrics[f"G4_{ab}_f1"] = m.get("acc"), m.get("macro_f1")

    import reevaluate
    reevaluate.write_summary(cfg, extra_lines=[f"消融运行目录：{run.dir}", f"训练运行目录：{tr}",
                                               f"配对基线 G1 来自：{te}", f"本次消融：{', '.join(a.only)}"],
                             outputs_dir=outputs, summary_path=run.path("summary.md"))
    run.finish(metrics, "ok" if not failures else "failed")
    if failures:
        print("[ablation] 失败的消融:", failures)


if __name__ == "__main__":
    main()
