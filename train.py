"""一键训练：阶段0基线 -> G1 验证集(校准集) -> 训练集两轮推理(偏好对来源) -> DPO 微调(每个 seed) -> G4 测试集评估 -> 汇总。

用法（在项目根目录）:
    python train.py                      # 默认 seed 0，完整流程约 25 分钟
    python train.py --seeds 0 1 2        # 多 seed 稳定性（每个 seed 约 12 分钟）
    python train.py --limit 64 --name smoke   # 小样本冒烟测试
    python train.py --skip_baseline      # 复用逻辑：跳过阶段0（不推荐，G3 仲裁需要该模型）
    python train.py --resume_from <被中断的训练运行目录>   # 训练被中断后：从已保存的推理进度继续

训练集两轮推理（MOSEI 约 1 小时 50 分）会按批把结果存到 outputs/G2_train.json.partial，中断后不丢失；
推理过程每隔约 1 分钟打印一次进度。DPO 训练本身不保存断点，中断后需要重新训练。

所有数据按日期保存: runs/YYYY-MM-DD/HHMMSS_train[_<name>]/
    config.json args.json env.json log.txt run.json
    baseline/      阶段0 模型与报告
    outputs/       G1_valid / G2_train / G4 的逐样本输出与指标
    dpo_adapter*/  LoRA adapter、偏好对 pairs.json、训练日志 train_log.json
    summary.md     本次训练结果的汇总表
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)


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

def read_metrics(path):
    if not os.path.exists(path):
        return {}
    from utils import load_json
    return load_json(path).get("metrics_raw", {}) or {}


def main():
    from utils import load_config, load_json
    from runlog import Run

    ap = argparse.ArgumentParser(description="MSA-SCL 一键训练", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=None, help="运行名称（写入目录名，便于识别）")
    ap.add_argument("--config", default=None, help="配置文件路径（默认 configs/rtx5080_config.json）")
    ap.add_argument("--limit", type=int, default=None, help="每个划分最多使用的样本数（仅用于冒烟测试）")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="DPO 随机种子列表")
    ap.add_argument("--skip_baseline", action="store_true", help="跳过阶段0基线")
    ap.add_argument("--skip_g1_valid", action="store_true", help="跳过 G1 验证集（温度校准集）")
    ap.add_argument("--no_eval", action="store_true", help="训练后不在测试集上评估 G4")
    ap.add_argument("--resume_from", default=None,
                    help="上一次被中断的训练运行目录：接着用其中已保存的训练集两轮推理进度（其余步骤会重做）")
    a = ap.parse_args()
    cfg = load_config(a.config)
    run = Run("train", a.name, cfg, a)
    if a.resume_from:
        from runlog import carry_over_partials
        n = carry_over_partials(a.resume_from, run.path("outputs"))
        print(f"[train] 已带入上次运行的推理进度文件: {n} 个（来自 {a.resume_from}）" if n else
              f"[train] {a.resume_from} 中没有已保存的推理进度，推理从头开始")
    lim = ["--limit", a.limit] if a.limit else []
    carg = ["--config", os.path.abspath(a.config)] if a.config else []  # absolute path: children run with cwd=src
    os.makedirs(run.path("outputs"), exist_ok=True)
    metrics, failures = {}, []
    calib = run.path("outputs", "G1_valid.json")

    if not a.skip_baseline:
        if call("baseline.py", *carg, "--out_dir", run.path("baseline")) != 0:
            failures.append("baseline")
        rep = os.path.join(run.dir, "baseline", "phase0_report.json")
        if os.path.exists(rep):
            for seed, m in load_json(rep)["per_seed"].items():
                metrics[f"baseline_seed{seed}_acc"] = m["test_calibrated"]["acc"]
                metrics[f"baseline_seed{seed}_f1"] = m["test_calibrated"]["macro_f1"]

    if not a.skip_g1_valid:
        if call("run_inference.py", *carg, "--group", "G1", "--split", "valid", *lim, "--out", calib) != 0:
            failures.append("G1_valid")
        m = read_metrics(calib.replace(".json", ".metrics.json"))
        metrics["G1_valid_acc"], metrics["G1_valid_f1"] = m.get("acc"), m.get("macro_f1")

    g2train = run.path("outputs", "G2_train.json")
    if call("run_inference.py", *carg, "--group", "G2", "--split", "train", *lim, "--out", g2train) != 0:
        run.finish(metrics, "failed")
        sys.exit("训练集两轮推理失败，无法构造偏好对")
    t = read_metrics(g2train.replace(".json", ".metrics.json")).get("types", {})
    metrics.update({f"train_T{k}": t.get(k) for k in (1, 2, 3, 4)})
    cal = ["--calib_from", calib] if os.path.exists(calib) else []

    for s in a.seeds:
        out = run.path(f"dpo_adapter_seed{s}")
        if s == 0:
            out = run.path("dpo_adapter")
        if call("train_dpo.py", *carg, "--pairs_from", g2train, "--out", out, "--seed", s) != 0:
            failures.append(f"dpo_seed{s}")
            continue
        tl = os.path.join(out, "train_log.json")
        if os.path.exists(tl):
            metrics[f"dpo_seed{s}_pairs"] = load_json(tl)["pairs"]
        if a.no_eval:
            continue
        res = run.path("outputs", "G4_test.json" if s == 0 else f"G4_seed{s}_test.json")
        if call("run_inference.py", *carg, "--group", "G1", "--split", "test", "--adapter", out, *lim, *cal, "--out", res) != 0:
            failures.append(f"eval_seed{s}")
            continue
        m = read_metrics(res.replace(".json", ".metrics.json"))
        tag = "G4" if s == 0 else f"G4_seed{s}"
        metrics[f"{tag}_acc"], metrics[f"{tag}_f1"] = m.get("acc"), m.get("macro_f1")

    import reevaluate
    reevaluate.write_summary(cfg, extra_lines=[f"训练运行目录：{run.dir}"],
                             outputs_dir=run.path("outputs"), summary_path=run.path("summary.md"))
    run.finish(metrics, "ok" if not failures else "failed")
    if failures:
        print("[train] 失败步骤:", failures)


if __name__ == "__main__":
    main()
