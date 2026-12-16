"""Experiment driver. Each stage runs in a fresh python process so GPU memory is released between stages.

  python run_experiment.py --stage all            # full MVP: baseline -> G1..G3 -> DPO -> G4 -> summary
  python run_experiment.py --stage baseline       # Phase 0 only
  python run_experiment.py --stage g1 --limit 50  # smoke test
  python run_experiment.py --stage ablation       # 11 mandatory ablations (G3 gate/arbiter variants + DPO variants)
  python run_experiment.py --stage summary        # collect metrics into logs/summary.md
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run(script, *extra):
    cmd = [sys.executable, "-u", os.path.join(HERE, script), *map(str, extra)]
    print("\n>>>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        raise SystemExit(f"stage failed: {script} {extra}")


def stage_llava(stage, limit, calib):
    lim = ["--limit", limit] if limit else []
    cal = ["--calib_from", "logs/outputs/G1_valid.json"] if calib else []
    if stage == "g1_valid":
        run("run_inference.py", "--group", "G1", "--split", "valid", *lim)
    elif stage == "g1":
        run("run_inference.py", "--group", "G1", "--split", "test", *lim, *cal)
    elif stage == "g2":
        run("run_inference.py", "--group", "G2", "--split", "test", *lim, *cal)
    elif stage == "g3":
        run("run_inference.py", "--group", "G3", "--split", "test", *lim, *cal)
    elif stage == "g2_train":
        run("run_inference.py", "--group", "G2", "--split", "train", *lim)
    elif stage == "dpo":
        run("train_dpo.py")
    elif stage == "g4":
        run("run_inference.py", "--group", "G1", "--split", "test", "--adapter", "logs/dpo_adapter", *lim, *cal)
    elif stage == "ablation":
        # online ablations on G3 (gate / arbitration) and DPO-side ablations
        for ab in ("no_confidence", "no_arbitration", "pure_arbitration"):
            run("run_inference.py", "--group", "G3", "--split", "test", "--ablations", ab, *lim, *cal)
        for ab in ("invert_preference", "random_preference", "no_clt"):
            run("train_dpo.py", "--out", f"logs/dpo_adapter_{ab}", "--ablations", ab)
            run("run_inference.py", "--group", "G1", "--split", "test", "--adapter", f"logs/dpo_adapter_{ab}",
                "--out", f"logs/outputs/G4_{ab}_test.json", *lim, *cal)
        # Q+I training mode (ablation 8: Q-only vs Q+I)
        run("train_dpo.py", "--out", "logs/dpo_adapter_q_plus_i", "--prompt_mode", "Q_plus_I")
        run("run_inference.py", "--group", "G1", "--split", "test", "--adapter", "logs/dpo_adapter_q_plus_i",
            "--out", "logs/outputs/G4_q_plus_i_test.json", *lim, *cal)
    elif stage == "multi_seed":
        for s in (1, 2):
            run("train_dpo.py", "--seed", s, "--out", f"logs/dpo_adapter_seed{s}")
            run("run_inference.py", "--group", "G1", "--split", "test", "--adapter", f"logs/dpo_adapter_seed{s}",
                "--out", f"logs/outputs/G4_seed{s}_test.json", *lim, *cal)
    elif stage == "summary":
        summarize()
    else:
        raise SystemExit(f"unknown stage {stage}")


def summarize():
    from reevaluate import main as reevaluate_main
    reevaluate_main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["all", "baseline", "g1_valid", "g1", "g2", "g3", "g2_train", "dpo", "g4", "ablation", "multi_seed", "summary"])
    ap.add_argument("--limit", type=int, default=None, help="cap number of samples per split (smoke test)")
    args = ap.parse_args()
    lim, cal = args.limit, True
    if args.stage == "all":
        run("baseline.py")
        for s in ("g1_valid", "g1", "g2", "g3", "g2_train", "dpo", "g4"):
            stage_llava(s, lim, cal)
        summarize()
    else:
        stage_llava(args.stage, lim, cal)
