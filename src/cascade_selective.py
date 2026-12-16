"""Valid-selected confidence cascade baseline for the IJCNN study.

Methods compared on the same valid/test split:
  * expert_only: MulT-style feature expert with its calibrated confidence;
  * llm_only: G1 LLM confidence (P(generated class));
  * expert_then_llm: use the expert when expert_conf >= tau_E, otherwise use the LLM
    when llm_conf >= tau_L, otherwise abstain.

All thresholds are selected on valid to maximise coverage subject to empirical valid
risk <= target_risk. Test is evaluated once with the selected thresholds.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M
from baseline import MulTSimple, evaluate
from data import infer_feature_dims, load_mosi, make_loader
from utils import get_device, load_config, project_path


def load_llm(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    y = np.array([int(o["gold"]) for o in d])
    pred = np.array([int(o["final"]) for o in d])
    probs = np.array([o["I"]["probs"] for o in d], dtype=float)
    conf = probs[np.arange(len(pred)), pred]
    return y, pred, conf, probs


def calibrate_llm(probs, pred, y_valid, probs_test, pred_test):
    """Temperature-scale the LLM's class probabilities on valid and take P(generated label)."""
    logits = np.log(np.clip(probs, 1e-8, 1.0))
    T = float(M.fit_temperature(logits, y_valid))
    pv = np.exp(logits / T)
    pv = pv / pv.sum(axis=1, keepdims=True)
    cv = pv[np.arange(len(pred)), pred]
    logits_t = np.log(np.clip(probs_test, 1e-8, 1.0))
    pt = np.exp(logits_t / T)
    pt = pt / pt.sum(axis=1, keepdims=True)
    ct = pt[np.arange(len(pred_test)), pred_test]
    return cv, ct, T, pv, pt


def best_prob_fusion(y, e_probs, l_probs, target_risk, step=0.05):
    """Convex probability fusion; weight and threshold selected on valid."""
    best = None
    for w in np.arange(0.0, 1.0001, step):
        probs = w * l_probs + (1.0 - w) * e_probs
        pred = probs.argmax(1)
        conf = probs.max(1)
        m = best_threshold_risk(y, pred, conf, target_risk)
        if m is None:
            continue
        if best is None or m["coverage"] > best["valid"]["coverage"]:
            best = dict(weight_llm=float(w), tau=m["tau"], valid=m)
    return best


def risk_metrics(y, pred, conf, tau):
    accept = conf >= tau
    if not accept.any():
        return dict(tau=float(tau), coverage=0.0, selective_acc=None, risk=None, accepted=0)
    acc = float((pred[accept] == y[accept]).mean())
    return dict(tau=float(tau), coverage=float(accept.mean()), selective_acc=acc,
                risk=float(1.0 - acc), accepted=int(accept.sum()))


def best_threshold_risk(y, pred, conf, target_risk, step=0.01):
    best = None
    for tau in np.unique(conf)[::-1]:
        m = risk_metrics(y, pred, conf, tau)
        if m["risk"] is None:
            continue
        if m["risk"] <= target_risk + 1e-12 and (best is None or m["coverage"] > best["coverage"]):
            best = m
    return best


def cascade_metrics(y, e_pred, e_conf, l_pred, l_conf, tau_e, tau_l):
    use_e = e_conf >= tau_e
    use_l = (~use_e) & (l_conf >= tau_l)
    accept = use_e | use_l
    pred = np.where(use_e, e_pred, l_pred)
    if not accept.any():
        return dict(tau_e=float(tau_e), tau_l=float(tau_l), coverage=0.0,
                    selective_acc=None, risk=None, accepted=0)
    acc = float((pred[accept] == y[accept]).mean())
    return dict(tau_e=float(tau_e), tau_l=float(tau_l), coverage=float(accept.mean()),
                selective_acc=acc, risk=float(1.0 - acc), accepted=int(accept.sum()))


def best_cascade(y, e_pred, e_conf, l_pred, l_conf, target_risk):
    """Exact valid threshold search for expert -> LLM -> abstain."""
    best = None
    e_candidates = list(np.unique(e_conf))
    e_candidates.append(float(e_conf.max()) + 1e-6)  # expert never accepted: pure LLM fallback
    for tau_e in e_candidates:
        accept_e = e_conf >= tau_e
        n_e = int(accept_e.sum())
        err_e = int((e_pred[accept_e] != y[accept_e]).sum())
        rem = np.where(~accept_e)[0]
        if len(rem) == 0:
            cov = n_e / len(y)
            risk = err_e / n_e if n_e else 0.0
            if risk <= target_risk + 1e-12 and (best is None or cov > best["coverage"]):
                best = dict(tau_e=float(tau_e), tau_l=0.0, coverage=float(cov),
                            selective_acc=float(1.0 - risk), risk=float(risk), accepted=int(n_e))
            continue
        order = rem[np.argsort(-l_conf[rem])]
        corr = (l_pred[order] == y[order]).astype(int)
        cum_correct = np.cumsum(corr)
        # k = number of remaining samples accepted by the LLM threshold.
        for k in range(len(order) + 1):
            accepted = n_e + k
            if accepted == 0:
                continue
            errs = err_e + (k - int(cum_correct[k - 1]) if k else 0)
            risk = errs / accepted
            if risk > target_risk + 1e-12:
                continue
            cov = accepted / len(y)
            if best is None or cov > best["coverage"]:
                if k == 0:
                    tau_l = float(l_conf[rem].max()) + 1e-6
                elif k >= len(order):
                    tau_l = float(l_conf[rem].min()) - 1e-6
                else:
                    tau_l = float(l_conf[order[k - 1]])
                best = dict(tau_e=float(tau_e), tau_l=float(tau_l), coverage=float(cov),
                            selective_acc=float(1.0 - risk), risk=float(risk), accepted=int(accepted))
    return best


def load_expert(cfg, splits, ckpt, batch_size):
    device = get_device()
    b = cfg["baseline"]
    dims = infer_feature_dims(splits["train"])
    b.setdefault("audio_dim", dims["audio_dim"])
    b.setdefault("vision_dim", dims["vision_dim"])
    model = MulTSimple(b, cfg["data"]["num_classes"]).to(device)
    model.load_state_dict(torch.load(project_path(ckpt), map_location=device))
    model.eval()
    va = evaluate(model, make_loader(splits["valid"], batch_size, False), device)
    T = float(M.fit_temperature(va["logits"], va["labels"]))
    va = evaluate(model, make_loader(splits["valid"], batch_size, False), device, T=T)
    te = evaluate(model, make_loader(splits["test"], batch_size, False), device, T=T)
    model.to("cpu")
    torch.cuda.empty_cache()
    return va, te, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--llm_valid", required=True)
    ap.add_argument("--llm_test", required=True)
    ap.add_argument("--target_risk", type=float, default=0.10)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="cascade_selective")
    a = ap.parse_args()
    cfg = load_config(a.config)
    splits = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))
    va_e, te_e, T_e = load_expert(cfg, splits, a.ckpt, cfg["baseline"]["batch_size"])
    yv_l, pv_l, cv_l_raw, probs_v = load_llm(a.llm_valid)
    yt_l, pt_l, ct_l_raw, probs_t = load_llm(a.llm_test)
    assert np.array_equal(yv_l, va_e["labels"]), "valid order mismatch"
    assert np.array_equal(yt_l, te_e["labels"]), "test order mismatch"
    cv_l, ct_l, T_l, llm_v_probs, llm_t_probs = calibrate_llm(probs_v, pv_l, yv_l, probs_t, pt_l)

    methods = {}
    exp_v = best_threshold_risk(yv_l, va_e["pred"], va_e["conf"], a.target_risk)
    exp_t = risk_metrics(yt_l, te_e["pred"], te_e["conf"], exp_v["tau"])
    llm_v = best_threshold_risk(yv_l, pv_l, cv_l, a.target_risk)
    llm_t = risk_metrics(yt_l, pt_l, ct_l, llm_v["tau"])
    # cascade with calibrated expert conf and raw LLM conf; threshold search is still over all pairs
    cas_v = best_cascade(yv_l, va_e["pred"], va_e["conf"], pv_l, cv_l, a.target_risk)
    cas_t = cascade_metrics(yt_l, te_e["pred"], te_e["conf"], pt_l, ct_l,
                            cas_v["tau_e"], cas_v["tau_l"])
    fus_v = best_prob_fusion(yv_l, va_e["probs"], llm_v_probs, a.target_risk)
    if fus_v is not None:
        w = fus_v["weight_llm"]
        exp_t_fused = te_e["probs"] * (1.0 - w) + llm_t_probs * w
        fus_t = risk_metrics(yt_l, exp_t_fused.argmax(1), exp_t_fused.max(1), fus_v["tau"])
        fus_v = dict(weight_llm=w, tau=fus_v["tau"], **{k: v for k, v in fus_v["valid"].items() if k not in ("weight_llm", "tau")})
    else:
        fus_t = None
    methods["expert_only"] = dict(valid=exp_v, test=exp_t)
    methods["llm_only"] = dict(valid=llm_v, test=llm_t)
    methods["expert_then_llm"] = dict(valid=cas_v, test=cas_t)
    if fus_v is not None:
        methods["prob_fusion"] = dict(valid=fus_v, test=fus_t)

    out = dict(name=a.name, config=os.path.abspath(a.config), expert_ckpt=os.path.abspath(project_path(a.ckpt)),
               llm_valid=os.path.abspath(a.llm_valid), llm_test=os.path.abspath(a.llm_test),
               target_risk=a.target_risk, expert_T=T_e, llm_T=T_l,
               full_expert_test=dict(acc=float(te_e["acc"]), macro_f1=float(te_e["macro_f1"]), ece=float(te_e["ece"])),
               full_llm_test=dict(acc=float((pt_l == yt_l).mean())),
               methods=methods)
    os.makedirs(project_path(a.out_dir), exist_ok=True)
    with open(project_path(os.path.join(a.out_dir, "cascade_selective.json")), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = [f"# Valid-selected confidence cascade: {a.name}", "",
             f"- target risk: {a.target_risk}",
             f"- expert T: {T_e:.4f}; LLM T: {T_l:.4f}",
             "",
             "| method | tau / pair | valid coverage | valid risk | test coverage | test selective | test risk |",
             "|---|---|---|---|---|---|---|"]
    for name, r in methods.items():
        v, t = r["valid"], r["test"]
        if "weight_llm" in v:
            tau = f"w={v['weight_llm']}, tau={v['tau']}"
        elif "tau" in v:
            tau = f"{v['tau']}"
        else:
            tau = f"{v['tau_e']}, {v['tau_l']}"
        lines.append(f"| {name} | {tau} | {v['coverage']:.4f} | {v['risk']:.4f} | "
                     f"{t['coverage']:.4f} | {t['selective_acc']:.4f} | {t['risk']:.4f} |")
    lines += ["", "Thresholds are selected on valid (coverage-maximising under valid risk≤target). Test is evaluated once."]
    with open(project_path(os.path.join(a.out_dir, "summary.md")), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
