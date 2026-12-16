"""Derive G3 / G3' from saved G2 two-round outputs without re-running LLaVA.

G2 outputs already contain the initial answer I, revised answer R and the new class-posterior
probabilities. G3 only adds the confidence gate and the baseline-MulT arbitration, so it can be
computed post-hoc; this avoids a second expensive inference pass (P0, 2026-12-15).
"""
import argparse
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--g2_output", required=True)
    ap.add_argument("--out_prefix", required=True, help="output prefix; writes <prefix><name>_<split>.json")
    ap.add_argument("--arbiter_ckpt", default=None)
    ap.add_argument("--calib_from", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--only", nargs="+", default=["G3", "G3prime"], choices=["G3", "G3prime"])
    a = ap.parse_args()
    from utils import load_config, load_json, save_json
    cfg = load_config(a.config)
    if a.arbiter_ckpt:
        cfg["arbitration"]["ckpt"] = a.arbiter_ckpt
    from data import load_mosi
    import scl
    import metrics as M
    records = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))[a.split]
    by_id = {r["id"]: r for r in records}
    g2 = load_json(a.g2_output)
    # align records to the saved output order
    recs = [by_id[o["id"]] for o in g2]
    T = None
    if a.calib_from and os.path.exists(a.calib_from):
        val = load_json(a.calib_from)
        logits = np.log(np.clip([o["I"]["probs"] for o in val], 1e-9, 1.0))
        T = M.fit_temperature(logits, [o["gold"] for o in val])
        print(f"[posthoc] calibration T={T:.4f}")
    arbiter = scl.BaselineArbiter(cfg, a.arbiter_ckpt)
    for name in a.only:
        outputs = copy.deepcopy(g2)
        ablations = ["pure_arbitration"] if name == "G3prime" else []
        outputs = scl.apply_g3(outputs, recs, cfg, arbiter, ablations)
        if T is not None:
            outputs = scl.apply_temperature(outputs, T)
        raw = scl.evaluate_outputs(outputs, calibrated=False)
        cal = scl.evaluate_outputs(outputs, calibrated=True) if T is not None else None
        result = dict(group=name, ablations=ablations, split=a.split, adapter=None,
                      source_g2=a.g2_output, T=T or 1.0, metrics_raw=raw, metrics_calibrated=cal,
                      args=vars(a), config=cfg)
        out_json = f"{a.out_prefix}{name}_{a.split}.json"
        save_json(outputs, out_json)
        save_json(result, out_json.replace(".json", ".metrics.json"))
        print(f"[{name}] acc={raw['acc']:.4f} macroF1={raw['macro_f1']:.4f} coverage={raw['coverage']:.3f} "
              f"selective_acc={raw['selective_acc']:.4f} decisions={raw['decisions']}")
    arbiter.free()


if __name__ == "__main__":
    main()
