"""Calibrated selective fusion of a text BERT model and a MulT feature expert.

Uses per-sample BERT probabilities and the arbiter labels/confidences saved in G3' outputs.
Both components are temperature-scaled on valid; the fusion weight and the abstention threshold
are selected on valid to maximise coverage subject to valid risk <= target. Test is evaluated once.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M


def load_bert(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    y = np.array([int(o["gold"]) for o in d])
    pred = np.array([int(o["pred"]) for o in d])
    probs = np.array([o["probs"] for o in d], dtype=float)
    ids = [o.get("id") for o in d]
    return y, pred, probs, ids


def load_expert(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    y = np.array([int(o["gold"]) for o in d])
    label = np.array([int(o["arbiter"]["label"]) for o in d])
    conf = np.array([float(o["arbiter"]["conf"]) for o in d])
    ids = [o.get("id") for o in d]
    # binary: recover the other class probability from max probability
    probs = np.where(label[:, None] == 1, np.stack([1 - conf, conf], 1), np.stack([conf, 1 - conf], 1))
    return y, label, probs, ids


def calibrate(probs, labels):
    logits = np.log(np.clip(probs, 1e-8, 1.0))
    T = float(M.fit_temperature(logits, labels))
    p = np.exp(logits / T)
    p /= p.sum(1, keepdims=True)
    return p, T


def apply_T(probs, T):
    logits = np.log(np.clip(probs, 1e-8, 1.0))
    p = np.exp(logits / T)
    p /= p.sum(1, keepdims=True)
    return p


def risk_metrics(y, pred, conf, tau):
    accept = conf >= tau
    if not accept.any():
        return dict(tau=float(tau), coverage=0.0, selective_acc=None, risk=None, accepted=0)
    a = float((pred[accept] == y[accept]).mean())
    return dict(tau=float(tau), coverage=float(accept.mean()), selective_acc=a,
                risk=float(1 - a), accepted=int(accept.sum()))


def best_threshold(y, pred, conf, target):
    best = None
    for tau in np.unique(conf)[::-1]:
        m = risk_metrics(y, pred, conf, tau)
        if m["risk"] is None:
            continue
        if m["risk"] <= target + 1e-12 and (best is None or m["coverage"] > best["coverage"]):
            best = m
    return best


def best_fusion(y, b_probs, e_probs, target):
    best = None
    for w in np.arange(0.0, 1.0001, 0.05):
        probs = w * b_probs + (1 - w) * e_probs
        pred = probs.argmax(1)
        conf = probs.max(1)
        m = best_threshold(y, pred, conf, target)
        if m is None:
            continue
        if best is None or m["coverage"] > best["valid"]["coverage"]:
            best = dict(weight_bert=float(w), tau=m["tau"], valid=m)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bert_valid", required=True)
    ap.add_argument("--bert_test", required=True)
    ap.add_argument("--expert_valid", required=True)
    ap.add_argument("--expert_test", required=True)
    ap.add_argument("--target_risk", type=float, default=0.10)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="selective_fusion")
    a = ap.parse_args()
    yv, bv, pbv, idv = load_bert(a.bert_valid)
    yt, bt, pbt, idt = load_bert(a.bert_test)
    yv2, ev, pev_raw, idv2 = load_expert(a.expert_valid)
    yt2, et, pet_raw, idt2 = load_expert(a.expert_test)
    if not (np.array_equal(yv, yv2) and np.array_equal(yt, yt2)):
        raise SystemExit("valid/test gold labels are not aligned")
    if idv != idv2 or idt != idt2:
        raise SystemExit("ID order mismatch between BERT and expert files")
    bv_prob, Tb = calibrate(pbv, yv)
    bt_prob = apply_T(pbt, Tb)
    # fit the expert temperature on valid with the same label data
    ev_prob, Te = calibrate(pev_raw, yv)
    et_prob = apply_T(pet_raw, Te)
    out = dict(name=a.name, target_risk=a.target_risk, T_bert=Tb, T_expert=Te, methods={})
    for name, probs in (("bert_only", bv_prob), ("expert_only", ev_prob)):
        pred = probs.argmax(1); conf = probs.max(1)
        v = best_threshold(yv, pred, conf, a.target_risk)
        out["methods"][name] = dict(valid=v, test=None if v is None else risk_metrics(yt, (bt_prob if name == "bert_only" else et_prob).argmax(1), (bt_prob if name == "bert_only" else et_prob).max(1), v["tau"]))
        out["methods"][name]["test_probs"] = None
    # note: for the two single models, the test probabilities above are calibrated separately
    fus_v = best_fusion(yv, bv_prob, ev_prob, a.target_risk)
    if fus_v is not None:
        w = fus_v["weight_bert"]
        t_probs = w * bt_prob + (1 - w) * et_prob
        out["methods"]["prob_fusion"] = dict(
            weight_bert=w, tau=fus_v["tau"], valid=fus_v["valid"],
            test=risk_metrics(yt, t_probs.argmax(1), t_probs.max(1), fus_v["tau"]))
    else:
        out["methods"]["prob_fusion"] = None
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "selective_fusion.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = [f"# Selective BERT/expert fusion: {a.name}", "", f"- target risk: {a.target_risk}; T_bert={Tb:.4f}, T_expert={Te:.4f}", "",
             "| method | valid coverage/selective | test coverage/selective | test risk |", "|---|---|---|---|"]
    for name, r in out["methods"].items():
        if r is None or r.get("valid") is None:
            lines.append(f"| {name} | NA | NA | NA |")
            continue
        v, t = r["valid"], r["test"]
        lines.append(f"| {name} | {v['coverage']:.4f}/{v['selective_acc']:.4f} | "
                     f"{t['coverage']:.4f}/{t['selective_acc']:.4f} | {t['risk']:.4f} |")
    lines += ["", "Thresholds and fusion weights selected on valid; test evaluated once."]
    with open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
