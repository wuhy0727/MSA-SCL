"""Phase 0: classical multimodal baseline on MOSI features (MulT-style cross-modal transformer).

Validates, without any 7B LLM, the core SCL concepts: two-round answers, T1-T4 error types,
consistency event risk, three-condition gating, calibration (temperature scaling), risk-coverage.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

import metrics as M
from data import export_json, load_mosi, make_loader
from utils import Timer, get_device, load_config, peak_mem_gb, project_path, save_json, set_seed


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.d_k = heads, d // heads
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.ln, self.drop = nn.LayerNorm(d), nn.Dropout(dropout)

    def forward(self, x, ctx=None):
        ctx = x if ctx is None else ctx
        B, Lx, d = x.shape
        q = self.q(x).view(B, Lx, self.h, self.d_k).transpose(1, 2)
        k = self.k(ctx).view(B, ctx.shape[1], self.h, self.d_k).transpose(1, 2)
        v = self.v(ctx).view(B, ctx.shape[1], self.h, self.d_k).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-2, -1) / self.d_k ** 0.5, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, Lx, d)
        return self.ln(x + self.drop(self.o(out)))


class MulTSimple(nn.Module):
    """Text (BERT 768) + audio + vision: cross-modal attention + self-attention fusion.
    audio_dim / vision_dim are taken from cfg (defaults 5/20 for MOSI; MOSEI is 74/35)."""

    def __init__(self, cfg, num_classes=3):
        super().__init__()
        d, h, p = cfg["d_model"], cfg["heads"], cfg["dropout"]
        a_dim, v_dim = int(cfg.get("audio_dim", 5)), int(cfg.get("vision_dim", 20))
        self.tp, self.ap, self.vp = nn.Linear(768, d), nn.Linear(a_dim, d), nn.Linear(v_dim, d)
        self.t_a, self.t_v = Attention(d, h, p), Attention(d, h, p)
        self.a_t, self.v_t = Attention(d, h, p), Attention(d, h, p)
        self.self_attn = Attention(d, h, p)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))
        self.head, self.reg = nn.Linear(d, num_classes), nn.Linear(d, 1)

    def forward(self, text, audio, vision):
        t, a, v = self.tp(text), self.ap(audio), self.vp(vision)
        t = self.t_v(self.t_a(t, a), v)
        a, v = self.a_t(a, t), self.v_t(v, t)
        seq = torch.cat([t, a, v], 1)
        seq = self.self_attn(seq + self.ff(seq))
        pooled = seq.mean(1)
        return self.head(pooled), self.reg(pooled).squeeze(-1)


@torch.no_grad()
def predict(model, loader, device, mc_dropout=0):
    """Returns per-sample labels, logits (averaged over MC-dropout passes when mc_dropout>0), reg."""
    model.train() if mc_dropout else model.eval()
    ys, logits_all, regs = [], [], []
    for b in loader:
        args = (b["text"].to(device), b["audio"].to(device), b["vision"].to(device))
        if mc_dropout:
            acc = 0
            for _ in range(mc_dropout):
                acc = acc + torch.softmax(model(*args)[0].float(), -1)
            logits = torch.log(acc / mc_dropout + 1e-8)
        else:
            logits, reg = model(*args)
            logits = logits.float()
            regs.append(reg.float().cpu())
        logits_all.append(logits.cpu())
        ys.append(b["label"])
    logits = torch.cat(logits_all)
    return dict(labels=torch.cat(ys).numpy(), logits=logits.numpy(), reg=torch.cat(regs).numpy() if regs else None)


def evaluate(model, loader, device, T=1.0, mc_dropout=0):
    out = predict(model, loader, device, mc_dropout)
    probs = torch.softmax(torch.from_numpy(out["logits"]) / T, -1).numpy()
    pred, conf = probs.argmax(1), probs.max(1)
    correct = pred == out["labels"]
    n_classes = out["logits"].shape[1]  # binary configs must not be scored as 3-class macro-F1
    m = M.classification_metrics(out["labels"], pred, n_classes=n_classes)
    e, mce = M.ece(conf, correct)
    out.update(pred=pred, probs=probs, conf=conf, correct=correct, T=T, **m, ece=e, mce=mce,
               risk_coverage=M.risk_coverage(conf, correct),
               coverage_at_risk10=M.coverage_at_risk(conf, correct, 0.10),
               acc_ci95=M.bootstrap_ci(correct.astype(float)))
    return out


def train_one(cfg, splits, seed, device):
    set_seed(seed)
    b = cfg["baseline"]
    model = MulTSimple(b, cfg["data"]["num_classes"]).to(device)
    opt = AdamW(model.parameters(), lr=b["lr"], weight_decay=1e-4)
    tr, va = make_loader(splits["train"], b["batch_size"], True), make_loader(splits["valid"], b["batch_size"], False)
    best, patience, best_state = -1.0, 0, None
    for ep in range(b["epochs"]):
        model.train()
        tot = 0.0
        for batch in tr:
            opt.zero_grad()
            logits, reg = model(batch["text"].to(device), batch["audio"].to(device), batch["vision"].to(device))
            y = batch["label"].to(device)
            loss = F.cross_entropy(logits, y) + b["reg_weight"] * F.l1_loss(reg, batch["reg"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(y)
        vm = evaluate(model, va, device)
        if vm["macro_f1"] > best:
            best, patience = vm["macro_f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        print(f"[baseline seed={seed}] epoch {ep + 1} loss={tot / len(tr.dataset):.4f} "
              f"valid acc={vm['acc']:.4f} macroF1={vm['macro_f1']:.4f} (best {best:.4f})", flush=True)
        if patience >= b["patience"]:
            break
    model.load_state_dict(best_state)
    return model


def _brief(m):
    return {k: m[k] for k in ("acc", "macro_f1", "ece", "mce", "coverage_at_risk10", "acc_ci95")}


def run_baseline(cfg, out_dir="logs/baseline"):
    os.makedirs(project_path(out_dir), exist_ok=True)
    splits = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))
    from data import infer_feature_dims
    dims = infer_feature_dims(splits["train"])
    cfg["baseline"].setdefault("audio_dim", dims["audio_dim"])
    cfg["baseline"].setdefault("vision_dim", dims["vision_dim"])
    # dataset-specific filename: MOSEI must not overwrite data/mosi_records.json (fixed 2026-12-15)
    stem = os.path.splitext(os.path.basename(cfg["data"]["mosi_pkl"]))[0].lower()
    tag = "mosei" if "mosei" in stem else ("mosi" if "mosi" in stem else stem)
    export_json(splits, f"data/{tag}_records.json")
    device = get_device()
    b = cfg["baseline"]
    te = make_loader(splits["test"], b["batch_size"], False)
    va = make_loader(splits["valid"], b["batch_size"], False)
    models, report = {}, {"per_seed": {}}
    for seed in b["seeds"]:
        with Timer(f"baseline seed={seed}"):
            model = train_one(cfg, splits, seed, device)
        models[seed] = model
        torch.save(model.state_dict(), project_path(os.path.join(out_dir, f"seed{seed}.pt")))
        T = M.fit_temperature(evaluate(model, va, device)["logits"], splits["valid"] and [r["label"] for r in splits["valid"]]) \
            if cfg["calibration"]["temperature_scaling"] else 1.0
        raw, cal = evaluate(model, te, device), evaluate(model, te, device, T=T)
        report["per_seed"][seed] = dict(T=T, test_raw=_brief(raw), test_calibrated=_brief(cal),
                                        confusion=M.confusion(raw["labels"], raw["pred"],
                                                              n_classes=int(cfg["data"]["num_classes"])))
        print(f"[baseline seed={seed}] TEST T={T:.3f} raw acc={raw['acc']:.4f} F1={raw['macro_f1']:.4f} ECE={raw['ece']:.4f} | "
              f"calibrated acc={cal['acc']:.4f} F1={cal['macro_f1']:.4f} ECE={cal['ece']:.4f}", flush=True)

    # ---- two-round analysis (I = initial answer, R = revised answer) ----
    I = evaluate(models[0], te, device)
    if b["round_r_mode"] == "second_seed" and len(models) > 1:
        R = evaluate(models[1], te, device)
    else:
        R = evaluate(models[0], te, device, mc_dropout=b["mc_samples"])
    consistent = I["pred"] == R["pred"]
    types = M.type_distribution(I["correct"], R["correct"])
    chi = M.chi_square_error_assoc(I["correct"], R["correct"])
    emp = float(1 - I["correct"][consistent].mean()) if consistent.any() else float("nan")
    # three-condition gate simulation (J = label agreement here; evidence text not available for features)
    g = cfg["gate"]
    keep = (I["conf"] >= g["tau_I"]) & (R["conf"] < g["tau_R"]) & (consistent.astype(float) >= g["tau_J"])
    final = np.where(keep, I["pred"], R["pred"])
    gate_metrics = M.classification_metrics(I["labels"], final,
                                            n_classes=int(cfg["data"]["num_classes"]))
    report["two_round"] = dict(
        round_r_mode=b["round_r_mode"], types=types, chi_square=chi,
        consistency_rate=float(consistent.mean()),
        empirical_p_err_given_consistent=emp,
        formula_p_err_given_consistent=types["p_err_given_consistent"],
        gate=dict(tau_I=g["tau_I"], tau_R=g["tau_R"], tau_J=g["tau_J"], keep_rate=float(keep.mean()),
                  keep_and_correct=float((keep & I["correct"]).mean()),
                  final_metrics=gate_metrics),
        risk_coverage_I=I["risk_coverage"],
    )
    print("\n[phase0] T1-T4:", {k: types[k] for k in ("T1", "T2", "T3", "T4")})
    print(f"[phase0] consistency={consistent.mean():.3f}  P(err|C) empirical={emp:.3f} formula(T4/(T1+T4))={types['p_err_given_consistent']:.3f} "
          f"independent={types['p_err_if_independent']:.3f}  chi2 p={chi['p_value']:.2e}")
    print(f"[phase0] gate keep={keep.mean():.3f} -> acc={gate_metrics['acc']:.4f} F1={gate_metrics['macro_f1']:.4f} "
          f"| I acc={I['acc']:.4f} | R acc={R['acc']:.4f}")
    report["peak_mem_gb"] = peak_mem_gb()
    report["config"] = dict(baseline=cfg["baseline"], calibration=cfg["calibration"], out_dir=out_dir)
    save_json(report, os.path.join(out_dir, "phase0_report.json"))
    print(f"[phase0] report -> {out_dir}/phase0_report.json")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out_dir", default="logs/baseline", help="directory for checkpoints and phase0_report.json")
    a = ap.parse_args()
    run_baseline(load_config(a.config), a.out_dir)
