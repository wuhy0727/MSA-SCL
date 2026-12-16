"""Per-sample MMIM (MMSA) selective baseline.

Loads a saved MMIM checkpoint, runs valid/test, converts regression predictions to binary
(truth>=0, pred>=0) and uses |regression prediction| as the confidence for selective prediction.
The confidence is not probabilistic; it is only used for ranking / coverage-risk analysis.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

# External MMSA source + compatibility stubs. Override with MMSA_SRC / MMSA_STUB.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("MMSA_SRC", os.path.join(ROOT, "third_party", "MMSA-master", "src")))
sys.path.insert(0, os.environ.get("MMSA_STUB", os.path.join(ROOT, "third_party", "mmsa_stub")))
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from MMSA import get_config_regression
from MMSA.data_loader import MMDataLoader
from MMSA.models import AMIO


def build_cfg(dataset):
    cfg = get_config_regression("mmim", dataset)
    data_dir = os.environ.get("MSA_DATA_DIR", os.path.join(ROOT, "data"))
    if dataset == "mosi":
        feat_path = os.path.join(data_dir, "mosi.pkl")
        dims = [768, 5, 20]
        train_samples = 1284
    elif dataset == "mosei":
        feat_path = os.path.join(data_dir, "mosei.pkl")
        dims = [768, 74, 35]
        train_samples = 16326
    else:
        raise ValueError(dataset)
    cfg.update(dict(
        featurePath=feat_path, need_data_aligned=True, need_model_aligned=False,
        seq_lens=[50, 50, 50], feature_dims=dims, use_bert=True, use_finetune=True,
        pretrained="bert-base-uncased", batch_size=32, early_stop=3, max_epochs=10,
        contrast=True, dataset_name=dataset, model_name="mmim", train_samples=train_samples,
        train_mode="regression",
        grad_clip=1.0, lr_main=0.001, lr_bert=5e-5,
        custom_feature=None, feature_T=None, feature_A=None, feature_V=None,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    ))
    return cfg


@torch.no_grad()
def infer(model, loader, device):
    ids, regs, preds = [], [], []
    for batch in loader:
        text = batch["text"].to(device)
        audio = batch["audio"].to(device)
        vision = batch["vision"].to(device)
        out = model(text, (audio, 0), (vision, 0))["M"].view(-1).cpu().numpy()
        preds.extend(out.tolist())
        regs.extend(batch["labels"]["M"].view(-1).cpu().numpy().tolist())
        if "id" in batch:
            ids.extend(list(batch["id"]))
    return np.array(ids), np.array(preds), np.array(regs)


def risk_metrics(y, pred, conf, tau):
    accept = conf >= tau
    if not accept.any():
        return dict(tau=float(tau), coverage=0.0, selective_acc=None, risk=None, accepted=0)
    a = float((pred[accept] == y[accept]).mean())
    return dict(tau=float(tau), coverage=float(accept.mean()), selective_acc=a,
                risk=float(1 - a), accepted=int(accept.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mosi", "mosei"])
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--target_risk", type=float, default=0.10)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="mmim_selective")
    a = ap.parse_args()
    cfg = build_cfg(a.dataset)
    print("config:", {k: cfg.get(k) for k in ("featurePath", "feature_dims", "max_epochs", "device")}, flush=True)
    dl = MMDataLoader(cfg, 0)
    model = AMIO(cfg).to(cfg["device"])
    state = torch.load(a.model_path, map_location=cfg["device"])
    model.load_state_dict(state)
    model.eval()
    device = cfg["device"]
    idv, regv, yv_raw = infer(model, dl["valid"], device)
    idt, regt, yt_raw = infer(model, dl["test"], device)
    yv = (yv_raw >= 0).astype(int)
    yt = (yt_raw >= 0).astype(int)
    pv = (regv >= 0).astype(int)
    pt = (regt >= 0).astype(int)
    cv = np.abs(regv)
    ct = np.abs(regt)
    # thresholds selected on valid to maximise coverage at risk <= target
    best = None
    for tau in np.unique(cv)[::-1]:
        m = risk_metrics(yv, pv, cv, tau)
        if m["risk"] is None:
            continue
        if m["risk"] <= a.target_risk + 1e-12 and (best is None or m["coverage"] > best["coverage"]):
            best = m
    if best is None:
        print("no threshold satisfies target risk on valid")
        return
    t = risk_metrics(yt, pt, ct, best["tau"])
    out = dict(name=a.name, dataset=a.dataset, model_path=os.path.abspath(a.model_path),
               target_risk=a.target_risk,
               full_valid=dict(acc=float((pv == yv).mean())),
               full_test=dict(acc=float((pt == yt).mean())),
               valid=best, test=t,
               note="confidence = |regression prediction|; not a probabilistic classifier")
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "mmim_selective.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = [f"# MMIM selective baseline: {a.name}", "",
             f"- dataset: {a.dataset}; target risk: {a.target_risk}",
             f"- full valid/test Acc: {out['full_valid']['acc']:.4f} / {out['full_test']['acc']:.4f}",
             f"- valid: coverage={best['coverage']:.4f}, selective={best['selective_acc']:.4f}, risk={best['risk']:.4f}",
             f"- test: coverage={t['coverage']:.4f}, selective={t['selective_acc']:.4f}, risk={t['risk']:.4f}",
             "- confidence = |regression prediction|; thresholds selected on valid; test evaluated once."]
    with open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
