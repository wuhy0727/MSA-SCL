"""Counterfactual-initial-answer evaluation (review question H1): does the DPO model's single-turn
ability depend on the initial-answer prompt seen during preference-pair construction?

Eval modes on the test split (single generation each):
  noI      question + a placeholder initial answer "(none given)"   (prompt format without a real I)
  wrongI   question + a WRONG initial answer (deterministic non-gold label as I)
Both run with the DPO adapter by default; pass --adapter "" to also test the base model.

Run:  python src/counterfactual_i.py [--adapter dir] [--limit N] [--modes noI wrongI]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    from utils import load_config, save_json, set_seed, peak_mem_gb, Timer
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="config json (default configs/rtx5080_config.json)")
    ap.add_argument("--adapter", default="logs/dpo_adapter", help="DPO adapter dir ('' = base model)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--calib_from", default=None, help="valid-split outputs json to fit temperature")
    ap.add_argument("--modes", nargs="+", default=["noI", "wrongI"], help="eval modes to run")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for k in ("hf_home", "hf_endpoint"):
        if cfg["model"].get(k):
            os.environ.setdefault("HF_HOME" if k == "hf_home" else "HF_ENDPOINT", cfg["model"][k])

    from data import load_mosi
    from llava import load_llava, predict_records, build_prompt_for
    import metrics as M
    import scl
    from utils import load_json
    set_seed(0)
    records = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))["test"]
    if a.limit:
        records = records[: a.limit]
    names = cfg["data"]["label_names"]
    calib = a.calib_from
    if calib is None:
        for c in ("logs/outputs/G1_valid.json",):
            if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), c)):
                calib = c
                break

    def wrong_i(r):
        gold = r["label"]
        n = len(names)
        return names[(gold + 1) % n if n > 1 else gold]

    model, proc = load_llava(cfg, adapter_dir=a.adapter or None)
    summary = {}
    for mode in a.modes:
        if mode == "noI":
            prev_texts = ["(none given)"] * len(records)
            tag = "G4_noI" if a.adapter else "G1_noI"
        elif mode == "wrongI":
            prev_texts = [wrong_i(r) for r in records]
            tag = "G4_wrongI" if a.adapter else "G1_wrongI"
        else:
            raise ValueError(mode)
        with Timer(f"{tag} (n={len(records)})"):
            outs = predict_records(model, proc, records, cfg, "q_plus_i", prev_texts=prev_texts)
        outputs = scl.finalize_g1([dict(id=r["id"], gold=r["label"], gold_name=r["label_name"], text=r["text"],
                                        ann_agreement=r["ann_agreement"], I=outs[i], turns=1)
                                   for i, r in enumerate(records)])
        m = scl.evaluate_outputs(outputs, calibrated=False)
        T = 1.0
        m_cal = None
        if calib and cfg["calibration"]["temperature_scaling"] and os.path.exists(calib):
            valid_out = load_json(calib)
            logits = np.log(np.clip([o["I"]["probs"] for o in valid_out], 1e-6, 1))
            T = M.fit_temperature(logits, [o["gold"] for o in valid_out])
            outputs = scl.apply_temperature(outputs, T)
            m_cal = scl.evaluate_outputs(outputs, calibrated=True)
        out_path = f"logs/outputs/{tag}_test.json"
        save_json(outputs, out_path)
        save_json(dict(group=tag, mode=mode, adapter=a.adapter, split="test", T=T,
                       metrics_raw=m, metrics_calibrated=m_cal, peak_mem_gb=peak_mem_gb(),
                       args=vars(a), config=cfg),
                  out_path.replace(".json", ".metrics.json"))
        summary[tag] = dict(acc=m["acc"], macro_f1=m["macro_f1"], ece=m["ece"], T=T)
        print(f"[{tag}] acc={m['acc']:.4f} macroF1={m['macro_f1']:.4f} ECE={m['ece']:.4f} T={T:.3f} -> {out_path}", flush=True)
    print("[counterfactual_i] summary:", summary, flush=True)


if __name__ == "__main__":
    main()
