"""Group-specific temperature calibration for G2/G3/G3' (P0 follow-up).

The earlier protocol fitted one temperature on G1 valid and applied it to every group, which is
inappropriate after the prompt/confidence changes. Here each group is calibrated on its own valid
outputs and the fitted T is applied to its test outputs. G2 uses the final-answer R distribution;
G3/G3' use the distribution of the round that supplied the final answer (I for keep/arbiter_I/
arbiter_both, R for arbiter_R/output_R, abstain excluded from fitting).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def final_round_key(o):
    dec = o.get("decision")
    if dec in ("keep_I", "arbiter_I", "arbiter_both"):
        return "I"
    if dec in ("arbiter_R", "output_R", "last_answer"):
        return "R"
    return None


def fit_group_T(outputs, group):
    import metrics as M
    X, y = [], []
    for o in outputs:
        if group == "G2":
            key = "R"
        else:
            key = final_round_key(o)
        if key is None or key not in o:
            continue
        X.append(np.log(np.clip(np.asarray(o[key]["probs"], dtype=float), 1e-9, 1.0)))
        y.append(int(o["gold"]))
    if not X:
        return None
    return M.fit_temperature(np.asarray(X), np.asarray(y))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--outputs_dir", required=True)
    a.add_argument("--groups", nargs="+", default=["G2", "G3", "G3prime"])
    a.add_argument("--apply_valid", action="store_true", help="also apply T to the valid outputs")
    args = a.parse_args()
    from utils import load_json, save_json
    import scl
    for g in args.groups:
        vp = os.path.join(args.outputs_dir, f"{g}_valid.json")
        tp = os.path.join(args.outputs_dir, f"{g}_test.json")
        if not (os.path.exists(vp) and os.path.exists(tp)):
            print(f"[{g}] skip: missing valid/test output")
            continue
        val = load_json(vp)
        T = fit_group_T(val, g)
        if T is None:
            print(f"[{g}] no labelled valid decisions; skip")
            continue
        test = load_json(tp)
        test = scl.apply_temperature(test, T)
        meta_p = tp.replace(".json", ".metrics.json")
        meta = load_json(meta_p) if os.path.exists(meta_p) else {}
        meta.update(T=float(T), metrics_raw=scl.evaluate_outputs(test, calibrated=False),
                    metrics_calibrated=scl.evaluate_outputs(test, calibrated=True),
                    calibration="group-specific on valid")
        save_json(test, tp)
        save_json(meta, meta_p)
        if args.apply_valid:
            val = scl.apply_temperature(val, T)
            save_json(val, vp)
            vmp = vp.replace(".json", ".metrics.json")
            vm = load_json(vmp) if os.path.exists(vmp) else {}
            vm.update(T=float(T), metrics_raw=scl.evaluate_outputs(val, calibrated=False),
                      metrics_calibrated=scl.evaluate_outputs(val, calibrated=True),
                      calibration="group-specific on valid")
            save_json(vm, vmp)
        m = meta["metrics_calibrated"]
        print(f"[{g}] T={T:.4f} test calibrated ECE={m['ece']:.4f} acc={m['acc']:.4f} "
              f"coverage={m['coverage']:.3f} selective_acc={m['selective_acc']:.4f}")


if __name__ == "__main__":
    main()
