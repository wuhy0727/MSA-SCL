"""Expert-alone selective-prediction baseline (P0 follow-up, 2026-12-16).

Uses the Phase-0 MulT-style feature model (the same checkpoint type used as the G3 arbiter),
calibrates temperature on valid, chooses confidence thresholds on valid, and evaluates test once
per threshold.  Reports both the formal valid-selected operating points and the risk-coverage
curve; a 'matched' coverage target is allowed for comparing against G3 but must be labelled as a
diagnostic because that target comes from G3's test coverage.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M
from baseline import MulTSimple, evaluate
from data import infer_feature_dims, load_mosi, make_loader
from utils import get_device, load_config, project_path


def select_risk_threshold(conf, correct, target_risk):
    """Largest-coverage threshold on valid whose conditional risk <= target_risk."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    best = None
    for tau in np.unique(conf)[::-1]:
        accept = conf >= tau
        if not accept.any():
            continue
        risk = float(1.0 - correct[accept].mean())
        cov = float(accept.mean())
        if risk <= target_risk + 1e-12 and (best is None or cov > best[0]):
            best = (cov, float(tau), risk)
    if best is None:
        return float(conf.max()) + 1e-6, 0.0
    return best[1], best[0]


def select_coverage_threshold(conf, target_cov):
    """Threshold on valid giving coverage as close as possible to target (top-k by confidence)."""
    conf = np.asarray(conf, dtype=float)
    n = len(conf)
    k = max(1, min(n, int(np.ceil(target_cov * n))))
    order = np.argsort(-conf)
    if k >= n:
        tau = float(conf.min()) - 1e-9  # accept all
    else:
        tau = float((conf[order[k - 1]] + conf[order[k]]) / 2.0)
    return tau


def with_threshold(out, tau):
    accept = out["conf"] >= tau
    cov = float(accept.mean())
    sel = float((out["pred"][accept] == out["labels"][accept]).mean()) if accept.any() else None
    sel_f1 = None
    if accept.any():
        sel_f1 = float(M.classification_metrics(
            out["labels"][accept], out["pred"][accept],
            n_classes=int(out["logits"].shape[1]))["macro_f1"])
    return dict(threshold=float(tau), coverage=cov, selective_acc=sel, selective_macro_f1=sel_f1,
                accepted=int(accept.sum()))


def full_metrics(out):
    return dict(acc=float(out["acc"]), macro_f1=float(out["macro_f1"]),
                ece=float(out["ece"]), mce=float(out["mce"]),
                coverage_at_risk10=float(out["coverage_at_risk10"]),
                auc=float(roc_auc_score(out["correct"], out["conf"])),
                risk_coverage=out["risk_coverage"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True,
                    help="expert checkpoints, e.g. runs/.../baseline/seed0.pt seed1.pt")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--target_risk", type=float, default=0.10)
    ap.add_argument("--target_cov", type=float, nargs="*", default=[0.80],
                    help="valid-selected coverage targets; include a G3 test coverage only as a labelled diagnostic")
    ap.add_argument("--name", default="expert_selective")
    a = ap.parse_args()

    cfg = load_config(a.config)
    splits = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))
    dims = infer_feature_dims(splits["train"])
    cfg["baseline"].setdefault("audio_dim", dims["audio_dim"])
    cfg["baseline"].setdefault("vision_dim", dims["vision_dim"])
    device = get_device()
    b = cfg["baseline"]
    va_loader = make_loader(splits["valid"], b["batch_size"], False)
    te_loader = make_loader(splits["test"], b["batch_size"], False)

    out = dict(name=a.name, config=os.path.abspath(a.config), target_risk=a.target_risk,
               target_cov=list(a.target_cov), seeds={})
    os.makedirs(project_path(a.out_dir), exist_ok=True)
    all_seed_results = []
    for ckpt in a.ckpts:
        ckpt_path = project_path(ckpt)
        seed = os.path.splitext(os.path.basename(ckpt_path))[0]
        model = MulTSimple(b, cfg["data"]["num_classes"]).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()
        raw_va = evaluate(model, va_loader, device)
        T = float(M.fit_temperature(raw_va["logits"], raw_va["labels"]))
        va = evaluate(model, va_loader, device, T=T)
        te = evaluate(model, te_loader, device, T=T)
        risk_tau, risk_valid_cov = select_risk_threshold(va["conf"], va["correct"], a.target_risk)
        res = dict(ckpt=os.path.abspath(ckpt_path), seed=seed, T=T,
                   valid_full=full_metrics(va), test_full=full_metrics(te),
                   risk_target=a.target_risk,
                   risk_valid_average_coverage=risk_valid_cov,
                   risk_valid=with_threshold(va, risk_tau),
                   risk_test=with_threshold(te, risk_tau),
                   coverage_targets=[])
        for c in a.target_cov:
            tau = select_coverage_threshold(va["conf"], c)
            res["coverage_targets"].append(dict(target_cov=c, tau_rule="valid_topk",
                                                threshold=tau,
                                                valid=with_threshold(va, tau),
                                                test=with_threshold(te, tau)))
        out["seeds"][seed] = res
        all_seed_results.append(res)
        print(f"[expert] ckpt={ckpt} T={T:.3f} full valid/test acc={va['acc']:.4f}/{te['acc']:.4f} "
              f"test ECE={te['ece']:.4f}")
        print(f"[expert] risk<={a.target_risk:.2f} tau={risk_tau:.4f}: "
              f"valid cov/selective={res['risk_valid']['coverage']:.4f}/{res['risk_valid']['selective_acc']} "
              f"test cov/selective={res['risk_test']['coverage']:.4f}/{res['risk_test']['selective_acc']}")
        for c in res["coverage_targets"]:
            print(f"[expert] target cov={c['target_cov']:.4f}: valid/ test cov="
                  f"{c['valid']['coverage']:.4f}/{c['test']['coverage']:.4f} "
                  f"selective={c['valid']['selective_acc']}/{c['test']['selective_acc']}")
        model.to("cpu")
        torch.cuda.empty_cache()

    # Write JSON and a readable summary.  The first checkpoint is treated as the primary
    # (for G3 comparison it is seed0); additional checkpoints are robustness checks.
    with open(project_path(os.path.join(a.out_dir, "expert_selective.json")), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = [f"# Expert-alone selective baseline: {a.name}", "",
             f"- config: `{a.config}`",
             f"- checkpoints: {', '.join(out['seeds'].keys())}",
             f"- valid risk target: {a.target_risk}; coverage targets: {a.target_cov}",
             "",
             "## Full coverage", "",
             "| seed | valid Acc | test Acc | test Macro-F1 | test ECE | test AUC |",
             "|---|---|---|---|---|---|"]
    for seed, r in out["seeds"].items():
        lines.append(f"| {seed} | {r['valid_full']['acc']:.4f} | {r['test_full']['acc']:.4f} | "
                     f"{r['test_full']['macro_f1']:.4f} | {r['test_full']['ece']:.4f} | {r['test_full']['auc']:.4f} |")
    lines += ["", "## Valid-selected thresholds", "",
              "| seed | rule | tau | valid coverage | valid selective | test coverage | test selective | test full Acc |",
              "|---|---|---|---|---|---|---|---|"]
    for seed, r in out["seeds"].items():
        lines.append(f"| {seed} | risk<={a.target_risk:.2f} | {r['risk_test']['threshold']:.4f} | "
                     f"{r['risk_valid']['coverage']:.4f} | {r['risk_valid']['selective_acc']:.4f} | "
                     f"{r['risk_test']['coverage']:.4f} | {r['risk_test']['selective_acc']:.4f} | "
                     f"{r['test_full']['acc']:.4f} |")
        for c in r["coverage_targets"]:
            lines.append(f"| {seed} | valid-cov target {c['target_cov']:.4f} | {c['test']['threshold']:.4f} | "
                         f"{c['valid']['coverage']:.4f} | {c['valid']['selective_acc']:.4f} | "
                         f"{c['test']['coverage']:.4f} | {c['test']['selective_acc']:.4f} | "
                         f"{r['test_full']['acc']:.4f} |")
    lines += ["", "`test full Acc` is the accuracy with no abstention; the selective columns only cover accepted samples.",
              "Coverage targets taken from a G3 test coverage (e.g. 0.6272 for MOSEI) are diagnostics, not a pre-registered selection rule."]
    with open(project_path(os.path.join(a.out_dir, "summary.md")), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[expert] wrote {project_path(a.out_dir)}/summary.md")


if __name__ == "__main__":
    main()
