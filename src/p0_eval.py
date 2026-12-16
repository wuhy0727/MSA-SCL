"""P0 evaluation driver (2026-12-15): new class-posterior confidence, neutral revision prompt,
evidence condition disabled, and optional DPO-adapter evaluation.

Runs G1_valid (for calibration), G1_test, G2_test and optionally G4_test using one archived run.
G3/G3' can be derived post-hoc from the G2 outputs (see posthoc_gate.py) without another LLaVA pass.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)


def call(script, *extra):
    cmd = [sys.executable, "-u", os.path.join(SRC, script), *map(str, extra)]
    print("\n>>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", bufsize=1,
                         env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    return p.wait()


def main():
    from utils import load_config, load_json
    from runlog import Run
    ap = argparse.ArgumentParser(description="P0 evaluation")
    ap.add_argument("--config", required=True)
    ap.add_argument("--train_run", default=None, help="run dir with baseline/seed0.pt and dpo_adapter (optional)")
    ap.add_argument("--name", default="p0_conf_gate")
    ap.add_argument("--only", nargs="+", default=["G1_valid", "G1", "G2", "G3"],
                    choices=["G1_valid", "G1", "G2", "G3", "G4"])
    ap.add_argument("--adapter", default=None, help="override adapter dir for G4")
    ap.add_argument("--adapter_g1", action="store_true",
                    help="use --adapter for G1_valid/G1 too (e.g. re-evaluate an SFT or DPO adapter)")
    ap.add_argument("--tag", default="", help="filename prefix for G1_valid/G1 outputs")
    ap.add_argument("--layout", default=None, choices=["standard", "no_bos", "no_bos_eos", "bos_eos"])
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--calib_from", default=None, help="valid outputs json for temperature scaling")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    run = Run("p0", a.name, cfg, a)
    outputs = run.path("outputs")
    os.makedirs(outputs, exist_ok=True)
    g1_valid_name = f"{a.tag}G1_valid.json"
    g1_test_name = f"{a.tag}G1_test.json"
    carg = ["--config", os.path.abspath(a.config)]
    lim = ["--limit", a.limit] if a.limit else []
    lay = ["--layout", a.layout] if a.layout else []
    mnt = ["--max_new_tokens", a.max_new_tokens] if a.max_new_tokens else []
    calib = a.calib_from
    if "G1_valid" in a.only:
        extra = ["--adapter", a.adapter] if (a.adapter_g1 and a.adapter) else []
        rc = call("run_inference.py", *carg, "--group", "G1", "--split", "valid",
                  "--out", os.path.join(outputs, g1_valid_name), *lim, *lay, *mnt, *extra)
        if rc == 0 and os.path.exists(os.path.join(outputs, g1_valid_name)):
            calib = os.path.join(outputs, g1_valid_name)
        else:
            run.finish({}, "failed")
            sys.exit("G1_valid failed")
    elif calib is None:
        # fall back to the training run's valid output if present
        cand = os.path.join(os.path.abspath(a.train_run), "outputs", "G1_valid.json") if a.train_run else ""
        if cand and os.path.exists(cand):
            calib = cand
    cal = ["--calib_from", calib] if calib else []
    for g in ("G1", "G2"):
        if g in a.only:
            extra = ["--adapter", a.adapter] if (g == "G1" and a.adapter_g1 and a.adapter) else []
            rc = call("run_inference.py", *carg, "--group", g, "--split", "test",
                      *cal, "--out", os.path.join(outputs, g1_test_name if g == "G1" else f"{g}_test.json"),
                      *lim, *lay, *mnt, *extra)
            if rc != 0:
                print(f"[p0] {g} failed", flush=True)
    if "G3" in a.only and os.path.exists(os.path.join(outputs, "G2_test.json")):
        ckpt = None
        for c in ([os.path.join(os.path.abspath(a.train_run), "baseline", "seed0.pt")] if a.train_run else []) + [
                os.path.abspath(os.path.join(ROOT, "logs", "baseline", "seed0.pt"))]:
            if os.path.exists(c):
                ckpt = c
                break
        g3arg = ["--config", os.path.abspath(a.config), "--g2_output",
                 os.path.join(outputs, "G2_test.json"), "--out_prefix", outputs + os.sep]
        if ckpt:
            g3arg += ["--arbiter_ckpt", ckpt]
        if calib:
            g3arg += ["--calib_from", calib]
        call("posthoc_gate.py", *g3arg)
    if "G4" in a.only:
        adapter = a.adapter
        if adapter is None and a.train_run:
            adapter = os.path.join(os.path.abspath(a.train_run), "dpo_adapter")
        if adapter and os.path.exists(os.path.join(adapter, "adapter_model.safetensors")):
            call("run_inference.py", *carg, "--group", "G1", "--split", "test", "--adapter", adapter,
                 *cal, "--out", os.path.join(outputs, "G4_test.json"), *lim, *lay, *mnt)
        else:
            print("[p0] no DPO adapter found; skip G4", flush=True)
    import reevaluate
    extra = [f"p0 运行目录：{run.dir}"]
    if calib:
        extra.append(f"校准集：{calib}")
    if a.train_run:
        extra.append(f"训练运行目录：{a.train_run}")
    try:
        reevaluate.write_summary(cfg, extra_lines=extra, outputs_dir=outputs,
                                 summary_path=run.path("summary.md"))
    except Exception as e:
        print(f"[p0] summary failed: {e}", flush=True)
    run.finish({}, "ok")


if __name__ == "__main__":
    main()
