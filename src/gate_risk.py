"""Select G3 gate thresholds on valid for a target valid risk, then evaluate test once.

Inputs are G3' outputs (arbiter present for every sample).  For candidate (tau_I, tau_R), G3 keeps I when
conf_I >= tau_I and conf_R < tau_R, otherwise uses the already-computed arbitration decision (which may abstain).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def simulate(rows, tau_i, tau_r):
    y = np.array([o["gold"] for o in rows])
    I = np.array([o["I"]["label"] for o in rows])
    cI = np.array([o["I"]["conf"] for o in rows])
    cR = np.array([o["R"]["conf"] for o in rows])
    arb = np.array([o["final"] for o in rows])
    keep = (cI >= tau_i) & (cR < tau_r)
    pred = np.where(keep, I, arb)
    accept = pred >= 0
    if not accept.any():
        return dict(acc=float((pred == y).mean()), coverage=0.0, selective_acc=None,
                    risk=None, accepted=0, keep_rate=float(keep.mean()))
    sel = float((pred[accept] == y[accept]).mean())
    return dict(acc=float((pred == y).mean()), coverage=float(accept.mean()),
                selective_acc=sel, risk=float(1.0 - sel), accepted=int(accept.sum()),
                keep_rate=float(keep.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--target_risk", type=float, default=0.10)
    ap.add_argument("--step", type=float, default=0.01)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="g3_risk")
    a = ap.parse_args()
    val, test = load_rows(a.valid), load_rows(a.test)
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, a.step), 4)
    best = None
    for ti in grid:
        for tr in grid:
            m = simulate(val, ti, tr)
            if m["risk"] is None:
                continue
            if m["risk"] <= a.target_risk + 1e-12 and (best is None or m["coverage"] > best["coverage"]):
                best = dict(tau_i=float(ti), tau_r=float(tr), valid=m,
                            test=simulate(test, float(ti), float(tr)))
    os.makedirs(a.out_dir, exist_ok=True)
    if best is None:
        print("no threshold satisfies target risk on valid")
        return
    with open(os.path.join(a.out_dir, "gate_risk.json"), "w", encoding="utf-8") as f:
        json.dump(dict(name=a.name, target_risk=a.target_risk, step=a.step, best=best), f, ensure_ascii=False, indent=2)
    v, t = best["valid"], best["test"]
    lines = [f"# G3 valid-selected risk gate: {a.name}", "",
             f"- target valid risk: {a.target_risk}",
             f"- selected: tau_I={best['tau_i']}, tau_R={best['tau_r']}",
             f"- valid: coverage={v['coverage']:.4f}, selective={v['selective_acc']:.4f}, risk={v['risk']:.4f}, keep_rate={v['keep_rate']:.4f}",
             f"- test:  coverage={t['coverage']:.4f}, selective={t['selective_acc']:.4f}, risk={t['risk']:.4f}, keep_rate={t['keep_rate']:.4f}",
             "- thresholds selected on valid; test evaluated once."]
    with open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
