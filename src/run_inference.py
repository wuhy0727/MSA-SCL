"""Run online inference groups on a MOSI split with LLaVA-1.5-7B (NF4).

G1: single-turn direct answer (Q [+ optional frame]).
G2: initial answer -> critique/revise loop (consistency); reports both G2 (consistent-only) and G2' (last answer).
G3: one critique round + three-condition gate + heterogeneous arbitration.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    from utils import load_config, save_json, load_json, set_seed, peak_mem_gb, Timer
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="config json (default configs/rtx5080_config.json)")
    ap.add_argument("--group", required=True, choices=["G1", "G2", "G3"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory (e.g. logs/dpo_adapter) for G4")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ablations", default="", help="comma separated: no_jaccard,no_confidence,no_arbitration")
    ap.add_argument("--use_frames", action="store_true")
    ap.add_argument("--calib_from", default=None, help="valid-split outputs json to fit temperature")
    ap.add_argument("--arbiter_ckpt", default=None, help="override arbitration.ckpt (G3 arbiter weights)")
    ap.add_argument("--layout", default=None, choices=["standard", "no_bos", "no_bos_eos", "bos_eos"],
                    help="token layout for generation/scoring (standard for base/SFT; no_bos for old TRL DPO adapters)")
    ap.add_argument("--max_new_tokens", type=int, default=None,
                    help="override inference.max_new_tokens (useful for adapters that emit long explanations)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for k in ("hf_home", "hf_endpoint"):
        if cfg["model"].get(k):
            os.environ.setdefault("HF_HOME" if k == "hf_home" else "HF_ENDPOINT", cfg["model"][k])
    ablations = [a for a in args.ablations.split(",") if a]
    if args.arbiter_ckpt:
        cfg["arbitration"]["ckpt"] = args.arbiter_ckpt
    if args.layout:
        cfg["inference"]["layout"] = args.layout
    if args.max_new_tokens:
        cfg["inference"]["max_new_tokens"] = args.max_new_tokens

    from data import load_mosi
    from llava import load_llava
    import metrics as M
    import scl
    set_seed(0)
    records = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))[args.split]
    if args.limit:
        records = records[: args.limit]
    tag = args.adapter or args.group
    if args.adapter:
        tag = "G4"
    if "pure_arbitration" in ablations:
        tag = "G3prime"
    suffix = ("_" + "_".join(a for a in ablations if a != "pure_arbitration")) if ablations else ""
    out_path = args.out or f"logs/outputs/{tag}{suffix}_{args.split}.json"
    # long splits save their per-sample answers next to the output file, so an interrupted run can resume
    resume_path = out_path + ".partial" if args.out else None

    model, proc = load_llava(cfg, adapter_dir=args.adapter)
    with Timer(f"{tag} on {args.split} (n={len(records)})"):
        if args.group == "G1":
            from llava import predict_records
            part = scl.PartialState(resume_path, records, ("I",), f"G1|frames={bool(args.use_frames)}|adapter={args.adapter}")
            todo = part.todo("I")
            if todo:
                for i, x in zip(todo, predict_records(model, proc, [records[i] for i in todo], cfg, "answer",
                                                      use_frames=args.use_frames, sink=part.sink("I", todo))):
                    part.state["I"][i] = x
            part.save()
            I = part.state["I"]
            outputs = scl.finalize_g1([dict(id=r["id"], gold=r["label"], gold_name=r["label_name"], text=r["text"],
                                            ann_agreement=r["ann_agreement"], I=I[i], turns=1)
                                       for i, r in enumerate(records)])
        elif args.group == "G2":
            outputs = scl.finalize_g2(scl.run_two_rounds(model, proc, records, cfg, use_frames=args.use_frames,
                                                         resume_path=resume_path))
        else:
            arbiter = None if "no_arbitration" in ablations else scl.BaselineArbiter(cfg)
            outputs = scl.run_two_rounds(model, proc, records, cfg, use_frames=args.use_frames, resume_path=resume_path)
            outputs = scl.apply_g3(outputs, records, cfg, arbiter, ablations)
            if arbiter is not None:
                arbiter.free()
    del model
    import torch
    torch.cuda.empty_cache()

    metrics_raw = scl.evaluate_outputs(outputs, calibrated=False)
    T = 1.0
    if args.calib_from and cfg["calibration"]["temperature_scaling"]:
        valid_out = load_json(args.calib_from)
        logits = np.log(np.clip([o["I"]["probs"] for o in valid_out], 1e-6, 1))
        T = M.fit_temperature(logits, [o["gold"] for o in valid_out])
        outputs = scl.apply_temperature(outputs, T)
        metrics_cal = scl.evaluate_outputs(outputs, calibrated=True)
    else:
        metrics_cal = None
    result = dict(group=tag, ablations=ablations, split=args.split, adapter=args.adapter, T=T,
                  metrics_raw=metrics_raw, metrics_calibrated=metrics_cal, peak_mem_gb=peak_mem_gb(),
                  args=vars(args), config=cfg)
    save_json(outputs, out_path)
    save_json(result, out_path.replace(".json", ".metrics.json"))
    if resume_path and os.path.exists(resume_path):
        os.remove(resume_path)  # the complete output exists; the partial file is no longer needed
    m = metrics_raw
    print(f"\n[{tag} {args.split}] acc={m['acc']:.4f} (95%CI {m['acc_ci95'][0]:.3f}-{m['acc_ci95'][1]:.3f}) macroF1={m['macro_f1']:.4f} "
          f"ECE={m['ece']:.4f} abstain={m['abstain_rate']:.3f}", flush=True)
    if metrics_cal:
        print(f"[{tag} {args.split}] calibrated T={T:.3f}: acc={metrics_cal['acc']:.4f} macroF1={metrics_cal['macro_f1']:.4f} ECE={metrics_cal['ece']:.4f}")
    if "types" in m:
        t = m["types"]
        print(f"[{tag}] I acc={m['I_acc']:.4f} R acc={m['R_acc']:.4f} consistency={m['consistency_rate']:.3f} avg_turns={m['avg_turns']:.2f} "
              f"T1-4={t['T1']}/{t['T2']}/{t['T3']}/{t['T4']} P(err|C) emp={m['empirical_p_err_given_consistent']:.3f} "
              f"formula={t['p_err_given_consistent']:.3f} chi2 p={m['chi_square']['p_value']:.2e}")
        if "g2_consistent_only" in m:
            print(f"[{tag}] consistent-only: coverage={m['g2_consistent_only']['coverage']:.3f} acc={m['g2_consistent_only']['acc']:.4f}")
    if "decisions" in m:
        print(f"[{tag}] decisions={m['decisions']} arbiter_agreement={m.get('arbiter_agreement_rate')}")
    print(f"[{tag}] peak GPU mem = {result['peak_mem_gb']:.2f} GB ; outputs -> {out_path}")


if __name__ == "__main__":
    main()
