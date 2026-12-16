"""Select G3 confidence-gate thresholds on valid and report test once (P0, 2026-12-15).

Inputs are G3' outputs (pure arbitration) so every sample has an arbiter decision; for a candidate
(tau_I, tau_R) the simulated G3 keeps I when conf_I >= tau_I and conf_R < tau_R, otherwise uses
the already-computed arbitration result.  This is exactly apply_g3's decision rule with the evidence
condition disabled.

Two operating-point criteria are printed:
  * best overall accuracy (abstentions count as wrong)
  * best selective accuracy subject to coverage >= --min_coverage
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cols(rows):
    y = np.array([o["gold"] for o in rows])
    I = np.array([o["I"]["label"] for o in rows])
    R = np.array([o["R"]["label"] for o in rows])
    cI = np.array([o["I"]["conf"] for o in rows])
    cR = np.array([o["R"]["conf"] for o in rows])
    arb = np.array([o["final"] for o in rows])
    return y, I, R, cI, cR, arb


def evaluate(rows, tauI, tauR):
    y, I, R, cI, cR, arb = cols(rows)
    keep = (cI >= tauI) & (cR < tauR)
    pred = np.where(keep, I, arb)
    cov = pred >= 0
    return dict(acc=float((pred == y).mean()), coverage=float(cov.mean()),
                selective_acc=float((pred[cov] == y[cov]).mean()) if cov.any() else None,
                keep_rate=float(keep.mean()))


def g1_selective(rows, coverage):
    y = np.array([o["gold"] for o in rows])
    I = np.array([o["I"]["label"] for o in rows])
    c = np.array([o["I"]["conf"] for o in rows])
    order = np.argsort(-c)
    k = max(1, int(round(coverage * len(y))))
    return float((I[order[:k]] == y[order[:k]]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid", required=True, help="G3prime_valid.json")
    ap.add_argument("--test", required=True, help="G3prime_test.json")
    ap.add_argument("--min_coverage", type=float, default=0.8)
    ap.add_argument("--step", type=float, default=0.1)
    a = ap.parse_args()
    val, test = load(a.valid), load(a.test)
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, a.step), 4)
    rows = []
    for ti in grid:
        for tr in grid:
            m = evaluate(val, ti, tr)
            rows.append((m["acc"], m["coverage"], m["selective_acc"], float(ti), float(tr)))
    best_acc = max(rows, key=lambda r: (r[0], r[1]))
    cov_rows = [r for r in rows if r[1] >= a.min_coverage]
    best_sel = max(cov_rows, key=lambda r: (r[2] if r[2] is not None else -1, r[1]))
    for name, choice in (("best_overall_acc", best_acc), ("best_selective_cov>=%.2f" % a.min_coverage, best_sel)):
        _, _, _, ti, tr = choice
        mv, mt = evaluate(val, ti, tr), evaluate(test, ti, tr)
        print(f"{name}: tau_I={ti} tau_R={tr}")
        print(f"  valid {mv}")
        print(f"  test  {mt}")
        print(f"  G1 selective at test coverage {mt['coverage']:.3f}: {g1_selective(test, mt['coverage']):.4f}")


if __name__ == "__main__":
    main()
