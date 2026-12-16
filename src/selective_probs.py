"""Selective baseline from per-sample class probabilities (e.g. BERT outputs)."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    y = np.array([int(o["gold"]) for o in d])
    pred = np.array([int(o["pred"]) for o in d])
    probs = np.array([o["probs"] for o in d], dtype=float)
    return y, pred, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--target_risk", type=float, default=0.10)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="selective_probs")
    a = ap.parse_args()
    yv, pv, probv = load(a.valid)
    yt, pt, probt = load(a.test)
    logits = np.log(np.clip(probv, 1e-8, 1.0))
    T = float(M.fit_temperature(logits, yv))
    pvc = np.exp(logits / T); pvc /= pvc.sum(1, keepdims=True)
    cv = pvc[np.arange(len(pv)), pv]
    logits_t = np.log(np.clip(probt, 1e-8, 1.0))
    ptc = np.exp(logits_t / T); ptc /= ptc.sum(1, keepdims=True)
    ct = ptc[np.arange(len(pt)), pt]

    def metrics(y, pred, conf, tau):
        acc = conf >= tau
        if not acc.any():
            return dict(tau=float(tau), coverage=0.0, selective_acc=None, risk=None, accepted=0)
        a = float((pred[acc] == y[acc]).mean())
        return dict(tau=float(tau), coverage=float(acc.mean()), selective_acc=a,
                    risk=float(1 - a), accepted=int(acc.sum()))

    best = None
    for tau in np.unique(cv)[::-1]:
        m = metrics(yv, pv, cv, tau)
        if m["risk"] is None:
            continue
        if m["risk"] <= a.target_risk + 1e-12 and (best is None or m["coverage"] > best["coverage"]):
            best = m
    if best is None:
        print("no threshold satisfies target risk on valid")
        return
    t = metrics(yt, pt, ct, best["tau"])
    out = dict(name=a.name, target_risk=a.target_risk, T=T, valid=best, test=t,
               full_test=dict(acc=float((pt == yt).mean()), ece=float(M.ece(ct, pt == yt)[0])))
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "selective_probs.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = [f"# BERT/class-prob selective baseline: {a.name}", "",
             f"- target risk: {a.target_risk}; T={T:.4f}",
             f"- valid: coverage={best['coverage']:.4f}, selective={best['selective_acc']:.4f}, risk={best['risk']:.4f}",
             f"- test: coverage={t['coverage']:.4f}, selective={t['selective_acc']:.4f}, risk={t['risk']:.4f}",
             f"- full test Acc={out['full_test']['acc']:.4f}, ECE={out['full_test']['ece']:.4f}",
             "- threshold selected on valid; test evaluated once."]
    with open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
