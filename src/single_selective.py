"""Single-answer selective baseline (G1/G2 or a fine-tuned adapter) with valid-selected threshold."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M


def load(path, field):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    y = np.array([int(o["gold"]) for o in d])
    pred = np.array([int(o["final"]) for o in d])
    probs = np.array([o[field]["probs"] for o in d], dtype=float)
    return y, pred, probs


def calibrate(probs, pred, y_valid, probs_test, pred_test):
    logits = np.log(np.clip(probs, 1e-8, 1.0))
    T = float(M.fit_temperature(logits, y_valid))
    pv = np.exp(logits / T)
    pv /= pv.sum(1, keepdims=True)
    cv = pv[np.arange(len(pred)), pred]
    logits_t = np.log(np.clip(probs_test, 1e-8, 1.0))
    pt = np.exp(logits_t / T)
    pt /= pt.sum(1, keepdims=True)
    ct = pt[np.arange(len(pred_test)), pred_test]
    return cv, ct, T


def metrics(y, pred, conf, tau):
    acc = conf >= tau
    if not acc.any():
        return dict(tau=float(tau), coverage=0.0, selective_acc=None, risk=None, accepted=0)
    a = float((pred[acc] == y[acc]).mean())
    return dict(tau=float(tau), coverage=float(acc.mean()), selective_acc=a,
                risk=float(1 - a), accepted=int(acc.sum()))


def select_risk(y, pred, conf, target):
    best = None
    for tau in np.unique(conf)[::-1]:
        m = metrics(y, pred, conf, tau)
        if m["risk"] is None:
            continue
        if m["risk"] <= target + 1e-12 and (best is None or m["coverage"] > best["coverage"]):
            best = m
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--field", default="R")
    ap.add_argument("--target_risk", type=float, default=0.10)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="single_selective")
    a = ap.parse_args()
    yv, pv, probv = load(a.valid, a.field)
    yt, pt, probt = load(a.test, a.field)
    cv, ct, T = calibrate(probv, pv, yv, probt, pt)
    v = select_risk(yv, pv, cv, a.target_risk)
    if v is None:
        print("no threshold satisfies target risk on valid")
        return
    t = metrics(yt, pt, ct, v["tau"])
    out = dict(name=a.name, target_risk=a.target_risk, field=a.field, T=T,
               valid=v, test=t,
               full_test=dict(acc=float((pt == yt).mean()),
                              ece=float(M.ece(ct, pt == yt)[0])))
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "single_selective.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    sel_v = f"{v['selective_acc']:.4f}" if v["selective_acc"] is not None else "NA"
    sel_t = f"{t['selective_acc']:.4f}" if t["selective_acc"] is not None else "NA"
    risk_t = f"{t['risk']:.4f}" if t["risk"] is not None else "NA"
    lines = [f"# Single-answer selective baseline: {a.name}", "",
             f"- field: {a.field}; target risk: {a.target_risk}; T={T:.4f}",
             f"- valid: coverage={v['coverage']:.4f}, selective={sel_v}, risk={v['risk']:.4f}",
             f"- test: coverage={t['coverage']:.4f}, selective={sel_t}, risk={risk_t}",
             "- threshold selected on valid; test evaluated once."]
    with open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
