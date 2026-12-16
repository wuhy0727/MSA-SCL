"""Simple fusion / arbitration baselines for P0.

Sources:
  * fine-tuned text encoder (BERT) predictions saved by text_baseline.py
  * multimodal feature model (MulT-style) checkpoints from a train run
  * optional LLM predictions (run_inference.py outputs with full-sequence label probabilities)

All source probabilities are temperature-calibrated on valid, fusion weights / rules are chosen
on valid only, and test is evaluated once.  This is a *simple* baseline, not the final method.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def temp_calibrate(probs, y):
    import metrics as M
    probs = np.clip(np.asarray(probs, dtype=float), 1e-9, 1.0)
    T = M.fit_temperature(np.log(probs), y)
    p = probs ** (1.0 / T)
    p = p / p.sum(1, keepdims=True)
    return p, T


def metrics(y, probs, tag=""):
    from sklearn.metrics import precision_recall_fscore_support
    import metrics as M
    y = np.asarray(y)
    probs = np.asarray(probs, dtype=float)
    pred = probs.argmax(1)
    correct = pred == y
    C = probs.shape[1]
    pr, rc, f1c, sup = precision_recall_fscore_support(y, pred, labels=list(range(C)), zero_division=0)
    e, mce = M.ece(probs.max(1), correct)
    return dict(tag=tag, n=int(len(y)), acc=float(correct.mean()),
                macro_f1=float(np.mean(f1c)), balanced_acc=float(np.mean(rc)),
                ece=float(e), mce=float(mce), per_class_f1=[float(x) for x in f1c],
                support=[int(x) for x in sup])


def load_json(path):
    import json
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_bert(run_dir, split, seeds):
    """Average calibrated probabilities across text-BERT seeds. Also returns labels."""
    by_id, probs_all, label_by_id = {}, [], {}
    for seed in seeds:
        rows = load_json(os.path.join(run_dir, "outputs", f"text_bert_seed{seed}_{split}.json"))
        for r in rows:
            if r["id"] not in by_id:
                by_id[r["id"]] = len(by_id)
                label_by_id[r["id"]] = int(r["gold"])
        p = np.zeros((len(rows), 0))
        p = np.asarray([r["probs"] for r in rows], dtype=float)
        probs_all.append(p)
    # all seeds share the same id order
    assert all(len(p) == len(by_id) for p in probs_all)
    ids = list(by_id.keys())
    y = np.array([label_by_id[i] for i in ids])
    stacked = np.stack([np.asarray(p) for p in probs_all], 0)  # (S,N,C) in row order of last file
    # reorder per seed to ids order (text_baseline writes the split order identically)
    return ids, y, stacked


def load_multimodal(cfg, train_run, seeds, split):
    from data import load_mosi, make_loader
    from baseline import MulTSimple, predict
    from utils import load_config, get_device, set_seed
    import metrics as M
    splits = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))
    records = splits[split]
    device = get_device()
    ps = []
    for seed in seeds:
        ck = os.path.join(train_run, "baseline", f"seed{seed}.pt")
        model = MulTSimple(cfg["baseline"], len(cfg["data"]["label_names"])).to(device)
        model.load_state_dict(torch.load(ck, map_location=device))
        model.eval()
        out = predict(model, make_loader(records, cfg["baseline"]["batch_size"], False), device)
        ps.append(out["logits"])
        del model
        torch.cuda.empty_cache()
    # per-seed temperature on valid is done by the caller; this returns raw logits
    ids = [r["id"] for r in records]
    y = np.array([r["label"] for r in records])
    return ids, y, np.stack(ps, 0)


def load_llm(path):
    rows = load_json(path)
    ids = [o["id"] for o in rows]
    y = np.array([o["gold"] for o in rows])
    probs = np.array([o["I"]["probs"] for o in rows], dtype=float)
    return ids, y, probs


def align(ids_ref, *args):
    """Return (y, [prob arrays]) aligned to ids_ref order."""
    pass


def main():
    a = argparse.ArgumentParser(description="Simple calibrated fusion baselines")
    a.add_argument("--config", required=True)
    a.add_argument("--bert_run", required=True, help="text_baseline run dir")
    a.add_argument("--bert_seeds", nargs="+", type=int, default=[0])
    a.add_argument("--multimodal_train_run", required=True, help="train run dir containing baseline/seed*.pt")
    a.add_argument("--multimodal_seeds", nargs="+", type=int, default=[0])
    a.add_argument("--llm_valid", default=None)
    a.add_argument("--llm_test", default=None)
    a.add_argument("--llm_name", default="LLM")
    a.add_argument("--name", default=None)
    args = a.parse_args()
    from utils import load_config, save_json
    from runlog import Run
    cfg = load_config(args.config)
    run = Run("fusion", args.name or "bert_multimodal", cfg, args)

    # --- load all sources and calibrate on valid ---
    bert_ids_v, bert_y_v, bert_p_v = load_bert(args.bert_run, "valid", args.bert_seeds)
    bert_ids_t, bert_y_t, bert_p_t = load_bert(args.bert_run, "test", args.bert_seeds)
    mm_ids_v, mm_y_v, mm_logits_v = load_multimodal(cfg, args.multimodal_train_run, args.multimodal_seeds, "valid")
    mm_ids_t, mm_y_t, mm_logits_t = load_multimodal(cfg, args.multimodal_train_run, args.multimodal_seeds, "test")
    # The BERT and MulT loaders iterate the same splits in the same order.
    assert bert_ids_v == mm_ids_v, "BERT and MulT valid records are not in the same order"
    assert bert_ids_t == mm_ids_t, "BERT and MulT test records are not in the same order"
    assert np.array_equal(bert_y_v, mm_y_v) and np.array_equal(bert_y_t, mm_y_t), "BERT/MulT labels differ"
    C = len(cfg["data"]["label_names"])
    P = {}
    info = {}
    # BERT: per-seed temperature on valid then average
    bert_ps_v, bert_ps_t, bt = [], [], {}
    for si, seed in enumerate(args.bert_seeds):
        pv = np.asarray([x for x in bert_p_v[si]], dtype=float)
        pv_c, T = temp_calibrate(pv, bert_y_v)
        pt = np.asarray([x for x in bert_p_t[si]], dtype=float)
        pt_c = pt ** (1.0 / T); pt_c = pt_c / pt_c.sum(1, keepdims=True)
        bert_ps_v.append(pv_c); bert_ps_t.append(pt_c); bt[seed] = T
    P["bert"] = (np.mean(bert_ps_v, 0), np.mean(bert_ps_t, 0))
    info["bert_T"] = bt
    # MulT: per-seed temperature on valid then average
    mm_ps_v, mm_ps_t, mt = [], [], {}
    for si, seed in enumerate(args.multimodal_seeds):
        logits_v = mm_logits_v[si]
        raw_v = torch.softmax(torch.from_numpy(logits_v), -1).numpy()
        pv_c, T = temp_calibrate(raw_v, mm_y_v)
        logits_t = mm_logits_t[si]
        raw_t = torch.softmax(torch.from_numpy(logits_t), -1).numpy()
        pt_c = raw_t ** (1.0 / T); pt_c = pt_c / pt_c.sum(1, keepdims=True)
        mm_ps_v.append(pv_c); mm_ps_t.append(pt_c); mt[seed] = T
    P["multimodal"] = (np.mean(mm_ps_v, 0), np.mean(mm_ps_t, 0))
    info["multimodal_T"] = mt
    names = ["bert", "multimodal"]
    if args.llm_valid and args.llm_test:
        li_v, ly_v, lp_v = load_llm(args.llm_valid)
        li_t, ly_t, lp_t = load_llm(args.llm_test)
        assert li_v == bert_ids_v and li_t == bert_ids_t, "LLM ids/order differ from BERT"
        pv = np.asarray(lp_v)
        pv_c, T = temp_calibrate(pv, ly_v)
        pt = np.asarray(lp_t); pt_c = pt ** (1.0 / T); pt_c = pt_c / pt_c.sum(1, keepdims=True)
        P[args.llm_name] = (pv_c, pt_c)
        info[f"{args.llm_name}_T"] = T
        names.append(args.llm_name)

    results = {"valid": {}, "test": {}}
    for split, y, idx in (("valid", bert_y_v, "valid"), ("test", bert_y_t, "test")):
        for n in names:
            pr = P[n][0 if split == "valid" else 1]
            results[split][n] = metrics(y, pr, n)
        # average and weighted average for every pair
        for a_, b_ in itertools.combinations(names, 2):
            pa, pb = P[a_][0 if split == "valid" else 1], P[b_][0 if split == "valid" else 1]
            results[split][f"avg({a_}+{b_})"] = metrics(y, (pa + pb) / 2, f"avg({a_}+{b_})")
            # majority vote; ties broken by probability average
            la, lb = pa.argmax(1), pb.argmax(1)
            vote = np.where(la == lb, la, (pa + pb).argmax(1))
            results[split][f"vote({a_}+{b_})"] = metrics(y, np.eye(C)[vote], f"vote({a_}+{b_})")
    # choose a single best pair/weight on valid (test only reported afterwards)
    best = None
    for a_, b_ in itertools.combinations(names, 2):
        pa = P[a_][0]; pb = P[b_][0]
        for w in np.linspace(0, 1, 21):
            pr = w * pa + (1 - w) * pb
            sc = metrics(bert_y_v, pr)["macro_f1"]
            if best is None or sc > best[0]:
                best = (sc, a_, b_, float(w))
    results["selected_on_valid"] = dict(score=best[0], first=best[1], second=best[2], weight=best[3])
    pa = P[best[1]][1]; pb = P[best[2]][1]
    pr = best[3] * pa + (1 - best[3]) * pb
    results["test"]["selected_weighted"] = metrics(bert_y_t, pr, f"weighted({best[1]},{best[2]},w={best[3]:.2f})")
    results["info"] = info
    save_json(results, run.path("fusion_results.json"))
    # print summary
    print(f"\n=== fusion ({args.name or 'bert_multimodal'}) ===")
    for split in ("valid", "test"):
        print(f"[{split}]")
        for k, v in results[split].items():
            print(f"  {k}: acc={v['acc']:.4f} macroF1={v['macro_f1']:.4f} balAcc={v['balanced_acc']:.4f} ECE={v['ece']:.4f}")
    print("selected on valid:", results["selected_on_valid"])
    run.finish({f"test_{k}_acc": v["acc"] for k, v in results["test"].items()}, "ok")


if __name__ == "__main__":
    main()
