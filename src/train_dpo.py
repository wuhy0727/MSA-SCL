"""G4: offline DPO fine-tuning of the LLaVA LoRA adapter on SelfCorSet preference pairs.

Pairs are produced by running G2 inference on the *training* split (run_experiment.py --stage g2_train),
then build_dpo_pairs(). Reference policy = the initial (adapter-disabled) base model.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    from utils import load_config, load_json, save_json, set_seed, Timer, peak_mem_gb, project_path
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="config json (default configs/rtx5080_config.json)")
    ap.add_argument("--pairs_from", default="logs/outputs/G2_train.json", help="G2 outputs on the training split")
    ap.add_argument("--out", default="logs/dpo_adapter")
    ap.add_argument("--ablations", default="", help="invert_preference,random_preference,no_clt")
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--max_pairs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0, help="seed for LoRA init / data order (multi-seed stability)")
    ap.add_argument("--prompt_mode", default=None, choices=["Q_only", "Q_plus_I", "mixed"],
                    help="override dpo.prompt_mode from the config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for k in ("hf_home", "hf_endpoint"):
        if cfg["model"].get(k):
            os.environ.setdefault("HF_HOME" if k == "hf_home" else "HF_ENDPOINT", cfg["model"][k])
    ablations = [a for a in args.ablations.split(",") if a]
    set_seed(args.seed)
    if args.prompt_mode:
        cfg["dpo"]["prompt_mode"] = args.prompt_mode

    from data import load_mosi
    import scl
    records = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))["train"]
    outputs = load_json(args.pairs_from)
    rec_by_id = {r["id"]: r for r in records}
    recs = [rec_by_id[o["id"]] for o in outputs]
    pairs, stats = scl.build_dpo_pairs(recs, outputs, cfg, ablations, seed=0)
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    print(f"[dpo] pairs={len(pairs)} stats={stats}", flush=True)
    save_json(dict(pairs=pairs, stats=stats, ablations=ablations), os.path.join(args.out, "pairs.json"))
    if not pairs:
        print("[dpo] no preference pairs; nothing to train")
        return

    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    from llava import load_llava

    class TextDPOTrainer(DPOTrainer):
        """TRL 0.19 routes any model whose config.model_type is a vision-2-seq type (incl. 'llava') through a
        processor-based path that requires an `images` column. Our prompts are text-only (Q-only), so we
        temporarily mark the config as non-vision during __init__ and restore it afterwards."""

        def __init__(self, *a, **k):
            cfg = (a[0] if a else k["model"]).config
            orig = cfg.model_type
            cfg.model_type = "llava_text_only"
            try:
                super().__init__(*a, **k)
            finally:
                cfg.model_type = orig

        @staticmethod
        def tokenize_row(features, processing_class, max_prompt_length, max_completion_length, add_special_tokens):
            """TRL 0.19 tokenizes the prompt with add_special_tokens=False (no BOS), while inference adds BOS.

            P0 (2026-12-15): prepend BOS here so future DPO runs use the same [BOS] prompt layout as
            standard inference / SFT. Old adapters were trained without BOS and must be evaluated with
            --layout no_bos. The prompt/completion boundary stays prompt + answer (no extra EOS).
            """
            out = DPOTrainer.tokenize_row(features, processing_class, max_prompt_length,
                                          max_completion_length, add_special_tokens)
            tok = processing_class
            if getattr(tok, "bos_token_id", None) is not None:
                ids = out["prompt_input_ids"]
                if not ids or ids[0] != tok.bos_token_id:
                    ids = [tok.bos_token_id] + ids
                    if max_prompt_length is not None:
                        ids = ids[-max_prompt_length:]
                    out["prompt_input_ids"] = ids
            return out

    d = cfg["dpo"]
    ds = Dataset.from_list([dict(prompt=p["prompt"], chosen=p["chosen"], rejected=p["rejected"]) for p in pairs])
    model, proc = load_llava(cfg, for_training=True)
    targs = DPOConfig(
        output_dir=project_path(args.out), beta=d["beta"], loss_type="sigmoid",
        learning_rate=d["lr"], num_train_epochs=args.epochs or d["epochs"],
        per_device_train_batch_size=d["batch_size"], gradient_accumulation_steps=d["grad_accum"],
        max_prompt_length=d["max_prompt_length"], max_length=d["max_length"],
        bf16=True, logging_steps=2, save_strategy="no", report_to=[],
        remove_unused_columns=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        padding_value=proc.tokenizer.pad_token_id, warmup_ratio=0.05, seed=args.seed,
    )
    trainer = TextDPOTrainer(model=model, args=targs, train_dataset=ds, processing_class=proc.tokenizer)
    with Timer("DPO training"):
        hist = trainer.train()
    trainer.save_model(project_path(args.out))
    proc.save_pretrained(project_path(args.out))
    log = [dict({k: (int(v) if k == "step" else float(v)) for k, v in s.items() if isinstance(v, (int, float))})
           for s in trainer.state.log_history]
    save_json(dict(pairs=len(pairs), pair_stats=stats, ablations=ablations, log=log, seed=args.seed,
                   prompt_mode=cfg["dpo"]["prompt_mode"], args=vars(args), dpo_config=cfg["dpo"], lora_config=cfg["lora"], gate_config=cfg["gate"],
                   peak_mem_gb=peak_mem_gb(), beta=d["beta"], lr=d["lr"], epochs=args.epochs or d["epochs"]),
              os.path.join(args.out, "train_log.json"))
    print(f"[dpo] saved adapter -> {args.out}; peak GPU mem = {peak_mem_gb():.2f} GB")


if __name__ == "__main__":
    main()
