"""Fine-tuned text-encoder baseline (BERT) on the raw statement text.

This is the strong pure-text baseline requested in P0: it shows how much a small, task-tuned
encoder gets on the same splits before any LLM prompt engineering.  It uses the cached
bert-base-uncased weights (default HF cache) and does NOT change the LLaVA cache settings.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def compute_metrics(y, probs):
    from sklearn.metrics import precision_recall_fscore_support
    import metrics as M
    y = np.asarray(y)
    probs = np.asarray(probs)
    pred = probs.argmax(1)
    correct = pred == y
    C = probs.shape[1]
    pr, rc, f1c, sup = precision_recall_fscore_support(y, pred, labels=list(range(C)), zero_division=0)
    e, mce = M.ece(probs.max(1), correct)
    return dict(
        n=int(len(y)), acc=float(correct.mean()), macro_f1=float(np.mean(f1c)),
        balanced_acc=float(np.mean(rc)), per_class_f1=[float(x) for x in f1c],
        per_class_recall=[float(x) for x in rc], support=[int(x) for x in sup],
        ece=float(e), mce=float(mce), acc_ci95=M.bootstrap_ci(correct.astype(float)),
        confusion=M.confusion(y, pred, n_classes=C),
    ), pred


def tokenize_split(tokenizer, records, max_length):
    enc = tokenizer([r["text"] for r in records], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt")
    labels = torch.tensor([r["label"] for r in records], dtype=torch.long)
    return enc["input_ids"], enc["attention_mask"], labels


def run_seed(cfg, splits, args, seed):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from torch.utils.data import DataLoader, TensorDataset
    from utils import set_seed, get_device
    set_seed(seed)
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "right"
    C = len(cfg["data"]["label_names"])
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=C, local_files_only=True).to(device)

    tr = tokenize_split(tokenizer, splits["train"], args.max_length)
    va = tokenize_split(tokenizer, splits["valid"], args.max_length)
    te = tokenize_split(tokenizer, splits["test"], args.max_length)

    ds_tr = TensorDataset(*tr)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, len(dl_tr) * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

    def predict(ids, am):
        model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(ids), args.batch_size * 4):
                ii = ids[s:s + args.batch_size * 4].to(device)
                aa = am[s:s + args.batch_size * 4].to(device)
                logits = model(input_ids=ii, attention_mask=aa).logits
                outs.append(torch.softmax(logits.float(), -1).cpu())
        return torch.cat(outs).numpy()

    best = dict(f1=-1.0, state=None, epoch=0)
    hist = []
    for ep in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for ii, aa, yy in dl_tr:
            ii, aa, yy = ii.to(device), aa.to(device), yy.to(device)
            opt.zero_grad()
            loss = model(input_ids=ii, attention_mask=aa, labels=yy).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(yy)
            n += len(yy)
        probs_va = predict(va[0], va[1])
        m_va, _ = compute_metrics(va[2].numpy(), probs_va)
        hist.append(dict(epoch=ep + 1, train_loss=tot / max(n, 1), valid_acc=m_va["acc"],
                         valid_macro_f1=m_va["macro_f1"]))
        print(f"[bert seed={seed}] epoch {ep + 1} loss={tot / max(n, 1):.4f} valid acc={m_va['acc']:.4f} "
              f"macroF1={m_va['macro_f1']:.4f}", flush=True)
        if m_va["macro_f1"] > best["f1"]:
            best = dict(f1=m_va["macro_f1"], state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        epoch=ep + 1)
    model.load_state_dict(best["state"])
    probs_va = predict(va[0], va[1])
    probs_te = predict(te[0], te[1])
    m_va, pred_va = compute_metrics(va[2].numpy(), probs_va)
    m_te, pred_te = compute_metrics(te[2].numpy(), probs_te)
    print(f"[bert seed={seed}] TEST acc={m_te['acc']:.4f} macroF1={m_te['macro_f1']:.4f} "
          f"balancedAcc={m_te['balanced_acc']:.4f} ECE={m_te['ece']:.4f}", flush=True)
    result = dict(seed=seed, best_epoch=best["epoch"], hist=hist, valid=m_va, test=m_te)
    return result, dict(valid=dict(pred=pred_va, probs=probs_va), test=dict(pred=pred_te, probs=probs_te))


def main():
    ap = argparse.ArgumentParser(description="Fine-tuned BERT text baseline")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    from utils import load_config, save_json
    from runlog import Run
    from data import load_mosi
    cfg = load_config(a.config)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run = Run("textbert", a.name or f"bert_{a.model.split('/')[-1]}", cfg, a)
    splits = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))
    results, metrics = {}, {}
    for seed in a.seeds:
        res, preds = run_seed(cfg, splits, a, seed)
        results[seed] = res
        for split in ("valid", "test"):
            rows = []
            for i, r in enumerate(splits[split]):
                rows.append(dict(id=r["id"], gold=int(r["label"]), pred=int(preds[split]["pred"][i]),
                                 probs=[float(x) for x in preds[split]["probs"][i]], text=r["text"]))
            save_json(rows, run.path("outputs", f"text_bert_seed{seed}_{split}.json"))
        metrics[f"seed{seed}_test_acc"] = res["test"]["acc"]
        metrics[f"seed{seed}_test_macro_f1"] = res["test"]["macro_f1"]
        metrics[f"seed{seed}_test_balanced_acc"] = res["test"]["balanced_acc"]
        metrics[f"seed{seed}_valid_acc"] = res["valid"]["acc"]
        metrics[f"seed{seed}_valid_macro_f1"] = res["valid"]["macro_f1"]
    save_json(dict(model=a.model, args=vars(a), results=results), run.path("text_bert_results.json"))
    accs = [results[s]["test"]["acc"] for s in a.seeds]
    print(f"\n[bert] test acc mean={np.mean(accs):.4f} std={np.std(accs):.4f} seeds={dict(zip(a.seeds, accs))}")
    run.finish(metrics, "ok")


if __name__ == "__main__":
    main()
