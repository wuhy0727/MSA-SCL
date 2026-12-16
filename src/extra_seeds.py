"""Extra DPO seeds for the multi-seed stability check, reusing an existing training run's
G2_train outputs (no re-inference needed).

Usage (project root):
    python extra_seeds.py --config configs/mosi_binary_neg.json \
        --train_run runs/2026-12-10/144426_train_bin_neg --seeds 1 2

For each seed: train_dpo.py (reuses G2_train.json) -> run_inference.py G4 eval on test split.
Results: <train_run>/outputs/G4_seed<s>_test.json ; console prints a per-seed summary.
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


def call(script, *extra):
    cmd = [sys.executable, "-u", os.path.join(SRC, script), *map(str, extra)]
    print("\n>>>", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=SRC).returncode


def main():
    ap = argparse.ArgumentParser(description="MSA-SCL multi-seed DPO stability (reuses G2_train outputs)")
    ap.add_argument("--config", default=None, help="config json, e.g. configs/mosi_binary_neg.json")
    ap.add_argument("--train_run", required=True, help="existing training run dir (needs outputs/G2_train.json)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2], help="extra seeds to run (default 1 2)")
    a = ap.parse_args()
    carg = ["--config", os.path.abspath(a.config)] if a.config else []  # children run with cwd=src

    pairs = os.path.join(a.train_run, "outputs", "G2_train.json")
    calib = os.path.join(a.train_run, "outputs", "G1_valid.json")
    if not os.path.exists(pairs):
        sys.exit(f"[seeds] missing {pairs}; run train.py first")
    cal = ["--calib_from", calib] if os.path.exists(calib) else []

    summary, failures = {}, []
    for s in a.seeds:
        out_dir = os.path.join(a.train_run, f"dpo_adapter_seed{s}")
        if call("train_dpo.py", *carg, "--pairs_from", pairs, "--out", out_dir, "--seed", s) != 0:
            failures.append(f"seed{s}_dpo")
            continue
        res = os.path.join(a.train_run, "outputs", f"G4_seed{s}_test.json")
        if call("run_inference.py", *carg, "--group", "G1", "--split", "test", "--adapter", out_dir,
                *cal, "--out", res) != 0:
            failures.append(f"seed{s}_eval")
            continue
        m = json.load(open(res.replace(".json", ".metrics.json"), encoding="utf-8"))["metrics_raw"]
        summary[f"seed{s}"] = dict(acc=m["acc"], macro_f1=m["macro_f1"])
        print(f"[seeds] seed {s}: acc={m['acc']:.4f} macroF1={m['macro_f1']:.4f} -> {res}", flush=True)

    print("\n[seeds] summary:", json.dumps(summary), flush=True)
    if failures:
        print("[seeds] failed steps:", failures)


if __name__ == "__main__":
    main()
