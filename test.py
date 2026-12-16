"""一键测试：在测试集上运行实验组并与 G1 做配对显著性检验，可选文本+单帧视觉对照。

用法（在项目根目录）:
    python test.py                              # 使用最近一次 train.py 产出的模型，运行 G1 G2 G3 G3prime G4 G4_two_round
    python test.py --train_run runs/2026-12-10/093000_train   # 指定训练运行目录
    python test.py --groups G1 G4               # 只跑部分组
    python test.py --use_frames --name frames   # 附加：文本+单帧视觉输入（需要 data/frames/）
    python test.py --limit 32 --name smoke      # 小样本冒烟测试
    python test.py --resume_from <被中断的测试目录>  # 测试被中断后：从已保存的推理进度继续

模型查找顺序：--train_run 指定目录（写 legacy 表示 12-09 的旧版三分类模型 logs/）> runs/latest_train.txt > 旧的 logs/baseline、logs/dpo_adapter。
注意：最近一次训练可能是另一种口径（二分类 / 其他数据集）的模型，跨口径测试务必用 --train_run 指定对应目录。
所有数据按日期保存: runs/YYYY-MM-DD/HHMMSS_test[_<name>]/（config.json、args.json、env.json、log.txt、
outputs/ 逐样本结果与指标、summary.md 汇总表与检验、run.json）。
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

ALL_GROUPS = ["G1", "G2", "G3", "G3prime", "G4", "G4_two_round"]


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


def exists(*parts):
    return os.path.exists(os.path.join(*parts))


def main():
    from utils import load_config, load_json, project_path
    from runlog import Run, latest_run, setting_mismatches, carry_over_partials

    ap = argparse.ArgumentParser(description="MSA-SCL 一键测试", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="测试集最多使用的样本数（仅用于冒烟测试）")
    ap.add_argument("--train_run", default=None, help="训练运行目录（默认最近一次 train.py）")
    ap.add_argument("--groups", nargs="+", default=ALL_GROUPS, choices=ALL_GROUPS)
    ap.add_argument("--use_frames", action="store_true", help="附带 data/frames/ 中的单帧图像作为视觉输入")
    ap.add_argument("--resume_from", default=None, help="上一次被中断的测试运行目录：接着用其中已保存的推理进度")
    a = ap.parse_args()
    cfg = load_config(a.config)

    tr = a.train_run or latest_run("train")
    if tr == "legacy":
        # the original 3-class models of 2026-12-09 live in logs/ (no dated train run exists for them)
        tr = project_path("logs")
        print("[test] 使用旧版三分类模型（logs/baseline、logs/dpo_adapter）")
    if tr:
        tr = os.path.abspath(tr)  # --train_run may be given relative to the project root
        print(f"[test] 使用训练运行目录: {tr}")
    ckpt = None
    for c in ([os.path.join(tr, "baseline", "seed0.pt")] if tr else []) + [project_path("logs/baseline/seed0.pt")]:
        if os.path.exists(c):
            ckpt = c
            break
    adapter = None
    for d in ([os.path.join(tr, "dpo_adapter")] if tr else []) + [project_path("logs/dpo_adapter")]:
        if exists(d, "adapter_model.safetensors"):
            adapter = d
            break
    calib = None
    for c in ([os.path.join(tr, "outputs", "G1_valid.json")] if tr else []) + [project_path("logs/outputs/G1_valid.json")]:
        if os.path.exists(c):
            calib = c
            break
    print(f"[test] 仲裁模型: {ckpt}\n[test] DPO adapter: {adapter}\n[test] 校准集: {calib}")
    bad = setting_mismatches(cfg, tr)
    if bad:
        sys.exit("[test] 已停止：测试配置与训练模型的设置不一致（数据集或标签口径不同），结果会无意义。\n"
                 "       请用 --train_run 指定与本次测试同口径的训练目录。差异：" + "; ".join(bad))

    run = Run("test", a.name, cfg, a)
    outputs = run.path("outputs")
    os.makedirs(outputs, exist_ok=True)
    if a.resume_from:
        n = carry_over_partials(a.resume_from, outputs)
        print(f"[test] 已带入上次运行的推理进度文件: {n} 个（来自 {a.resume_from}）" if n else
              f"[test] {a.resume_from} 中没有已保存的推理进度，推理从头开始")
    lim = ["--limit", a.limit] if a.limit else []
    carg = ["--config", os.path.abspath(a.config)] if a.config else []  # absolute path: children run with cwd=src
    cal = ["--calib_from", calib] if calib else []
    frames = ["--use_frames"] if a.use_frames else []
    arb = ["--arbiter_ckpt", ckpt] if ckpt else []
    plan = {
        "G1": ["--group", "G1", "--out", os.path.join(outputs, "G1_test.json"), *frames],
        "G2": ["--group", "G2", "--out", os.path.join(outputs, "G2_test.json"), *frames],
        "G3": ["--group", "G3", *arb, "--out", os.path.join(outputs, "G3_test.json"), *frames],
        "G3prime": ["--group", "G3", "--ablations", "pure_arbitration", *arb, "--out", os.path.join(outputs, "G3prime_test.json")],
        "G4": ["--group", "G1", "--adapter", adapter, "--out", os.path.join(outputs, "G4_test.json")],
        "G4_two_round": ["--group", "G2", "--adapter", adapter, "--out", os.path.join(outputs, "G4_G2mode_test.json")],
    }
    needs = {"G3": ckpt, "G3prime": ckpt, "G4": adapter, "G4_two_round": adapter}
    metrics, failures = {}, []
    for g in a.groups:
        if not needs.get(g, True):
            print(f"[test] 跳过 {g}：缺少前置模型，请先运行 train.py")
            continue
        if call("run_inference.py", *carg, "--split", "test", *plan[g], *lim, *cal) != 0:
            failures.append(g)
            continue
        m = {}
        mp = plan[g][plan[g].index("--out") + 1].replace(".json", ".metrics.json")
        if os.path.exists(mp):
            m = load_json(mp).get("metrics_raw", {}) or {}
        metrics[f"{g}_acc"], metrics[f"{g}_f1"] = m.get("acc"), m.get("macro_f1")

    import reevaluate
    reevaluate.write_summary(cfg, extra_lines=[f"测试运行目录：{run.dir}", f"训练运行目录：{tr}",
                                               f"仲裁模型：{ckpt}", f"DPO adapter：{adapter}",
                                               f"视觉输入：{'单帧' if a.use_frames else '无（纯文本）'}"],
                             outputs_dir=outputs, summary_path=run.path("summary.md"))
    run.finish(metrics, "ok" if not failures else "failed")
    if failures:
        print("[test] 失败的组:", failures)


if __name__ == "__main__":
    main()
