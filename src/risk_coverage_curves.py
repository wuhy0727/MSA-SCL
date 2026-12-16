"""Build risk-coverage CSVs and plots for the IJCNN benchmark (descriptive test curves)."""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M

# The SPECS below mirror the run layout used for the paper. Edit the paths to
# point at your own valid/test output JSON files before running.
MAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BR = MAIN

SPECS = {
    "mosi": {
        "G1": ("llm", os.path.join(MAIN, r"runs\2026-12-15\182931_p0_p0_mosi_g1\outputs\G1_valid.json"),
               os.path.join(MAIN, r"runs\2026-12-15\182931_p0_p0_mosi_g1\outputs\G1_test.json"), "I"),
        "G2": ("llm", os.path.join(MAIN, r"runs\2026-12-15\184227_p0_p0_mosi_g2\outputs\G2_valid.json"),
               os.path.join(MAIN, r"runs\2026-12-15\184227_p0_p0_mosi_g2\outputs\G2_test.json"), "R"),
        "SFT": ("llm", os.path.join(MAIN, r"runs\2026-12-15\185047_p0_p0_mosi_sft_conf\outputs\G4sft_G1_valid.json"),
                os.path.join(MAIN, r"runs\2026-12-15\185047_p0_p0_mosi_sft_conf\outputs\G4sft_G1_test.json"), "I"),
        "BERT": ("bert", os.path.join(MAIN, r"runs\2026-12-15\181426_textbert_bert_bert-base-uncased\outputs\text_bert_seed0_valid.json"),
                 os.path.join(MAIN, r"runs\2026-12-15\181426_textbert_bert_bert-base-uncased\outputs\text_bert_seed0_test.json"), None),
        "MulT expert": ("arbiter", os.path.join(MAIN, r"runs\2026-12-15\184227_p0_p0_mosi_g2\outputs\G3prime_valid.json"),
                        os.path.join(MAIN, r"runs\2026-12-15\184227_p0_p0_mosi_g2\outputs\G3prime_test.json"), None),
        "_g3": os.path.join(MAIN, r"runs\2026-12-15\184227_p0_p0_mosi_g2\outputs\G3_test.metrics.json"),
    },
    "mosei": {
        "G1": ("llm", os.path.join(MAIN, r"runs\2026-12-15\193149_p0_p0_mosei_g1\outputs\G1_valid.json"),
               os.path.join(MAIN, r"runs\2026-12-15\193149_p0_p0_mosei_g1\outputs\G1_test.json"), "I"),
        "G2": ("llm", os.path.join(BR, r"runs\2026-12-16\180500_mosei_g2_valid\G2_valid.json"),
               os.path.join(MAIN, r"runs\2026-12-16\093349_p0_p0_mosei_g2\outputs\G2_test.json"), "R"),
        "SFT": ("llm", os.path.join(MAIN, r"runs\2026-12-16\155327_p0_p0_mosei_sft1\outputs\G4sft_mosei1_G1_valid.json"),
                os.path.join(MAIN, r"runs\2026-12-16\155327_p0_p0_mosei_sft1\outputs\G4sft_mosei1_G1_test.json"), "I"),
        "BERT": ("bert", os.path.join(BR, r"runs\2026-12-16\182119_textbert_ijcnn_bert_mosei\outputs\text_bert_seed0_valid.json"),
                 os.path.join(BR, r"runs\2026-12-16\182119_textbert_ijcnn_bert_mosei\outputs\text_bert_seed0_test.json"), None),
        "MulT expert": ("arbiter", os.path.join(BR, r"runs\2026-12-16\180500_mosei_g2_valid\G3prime_valid.json"),
                        os.path.join(MAIN, r"runs\2026-12-16\093349_p0_p0_mosei_g2\outputs\G3prime_test.json"), None),
        "_g3": os.path.join(MAIN, r"runs\2026-12-16\093349_p0_p0_mosei_g2\outputs\G3_test.metrics.json"),
    },
}


def read_llm(path, field):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    y = np.array([o["gold"] for o in d])
    pred = np.array([o["final"] for o in d])
    probs = np.array([o[field]["probs"] for o in d], dtype=float)
    return y, pred, probs


def read_bert(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    y = np.array([o["gold"] for o in d])
    pred = np.array([o["pred"] for o in d])
    probs = np.array([o["probs"] for o in d], dtype=float)
    return y, pred, probs


def read_arbiter(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    y = np.array([o["gold"] for o in d])
    label = np.array([o["arbiter"]["label"] for o in d])
    conf = np.array([o["arbiter"]["conf"] for o in d], dtype=float)
    probs = np.where(label[:, None] == 1, np.stack([1 - conf, conf], 1), np.stack([conf, 1 - conf], 1))
    return y, label, probs


def calibrate(probs, labels, valid_probs, valid_labels):
    Tv = float(M.fit_temperature(np.log(np.clip(valid_probs, 1e-8, 1.0)), valid_labels))
    logits = np.log(np.clip(probs, 1e-8, 1.0))
    p = np.exp(logits / Tv)
    p /= p.sum(1, keepdims=True)
    return p, Tv


def curve(y, pred, conf, coverages):
    order = np.argsort(-conf)
    out = []
    for c in coverages:
        k = max(1, min(len(y), int(round(c * len(y)))))
        out.append(dict(coverage=float(k / len(y)), risk=float(1 - (pred[order[:k]] == y[order[:k]]).mean())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="runs/2026-12-16/risk_curves")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    coverages = list(np.round(np.arange(0.1, 1.0001, 0.05), 2))
    for ds, specs in SPECS.items():
        rows = []
        for name, spec in specs.items():
            if name == "_g3":
                continue
            kind, vp, tp, field = spec
            if kind == "llm":
                yv, pv, probv = read_llm(vp, field)
                yt, pt, probt = read_llm(tp, field)
            elif kind == "bert":
                yv, pv, probv = read_bert(vp)
                yt, pt, probt = read_bert(tp)
            elif kind == "arbiter":
                yv, pv, probv = read_arbiter(vp)
                yt, pt, probt = read_arbiter(tp)
            else:
                raise ValueError(kind)
            probv_c, T = calibrate(probv, yv, probv, yv)
            probt_c, _ = calibrate(probt, yt, probv, yv)
            conf_t = probt_c[np.arange(len(pt)), pt]
            for r in curve(yt, pt, conf_t, coverages):
                rows.append(dict(method=name, **r))
            print(ds, name, "T", round(T, 4), "AUC", round(float(roc_auc_score(pt == yt, conf_t)), 4))
        with open(os.path.join(a.out_dir, f"{ds}_curves.csv"), "w", encoding="utf-8") as f:
            f.write("method,coverage,risk\n")
            for r in rows:
                f.write(f"{r['method']},{r['coverage']:.4f},{r['risk']:.4f}\n")
        # Minimal dependency-free SVG plot.
        m = json.load(open(specs["_g3"], encoding="utf-8"))["metrics_raw"]
        W, H, ml, mr, mt, mb = 940, 600, 85, 230, 55, 75
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        all_risks = [r["risk"] for r in rows] + [1.0 - m["selective_acc"]]
        ymax = max(0.4, min(0.55, max(all_risks) * 1.15))
        def sx(x): return ml + x * (W - ml - mr)
        def sy(y): return H - mb - (y / ymax) * (H - mt - mb)
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">',
               f'<rect width="100%" height="100%" fill="white"/>',
               f'<text x="{W/2}" y="28" text-anchor="middle" font-size="20" font-family="Arial">{ds.upper()} risk-coverage (test)</text>']
        for i in range(6):
            rv = i * 0.1
            if rv > ymax: break
            yy = sy(rv)
            out.append(f'<line x1="{ml}" y1="{yy}" x2="{W-mr}" y2="{yy}" stroke="#dddddd"/>')
            out.append(f'<text x="{ml-10}" y="{yy+4}" text-anchor="end" font-size="12" font-family="Arial">{rv:.1f}</text>')
        out.append(f'<line x1="{ml}" y1="{sy(0.1)}" x2="{W-mr}" y2="{sy(0.1)}" stroke="#777" stroke-dasharray="5,5"/>')
        for i in range(0, 11):
            xv = i / 10
            xx = sx(xv)
            out.append(f'<line x1="{xx}" y1="{mt}" x2="{xx}" y2="{H-mb}" stroke="#f0f0f0"/>')
            out.append(f'<text x="{xx}" y="{H-mb+22}" text-anchor="middle" font-size="12" font-family="Arial">{xv:.1f}</text>')
        out.append(f'<text x="{(ml+W-mr)/2}" y="{H-25}" text-anchor="middle" font-size="15" font-family="Arial">coverage</text>')
        out.append(f'<text x="20" y="{(mt+H-mb)/2}" text-anchor="middle" font-size="15" font-family="Arial" transform="rotate(-90 20 {(mt+H-mb)/2})">selective risk</text>')
        for i, name in enumerate([n for n in specs if n != "_g3"]):
            rr = sorted([r for r in rows if r["method"] == name], key=lambda z: z["coverage"])
            pts = " ".join(f"{sx(r['coverage']):.1f},{sy(r['risk']):.1f}" for r in rr)
            col = colors[i % len(colors)]
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
            yy = mt + 20 + i * 22
            out.append(f'<line x1="{W-mr+20}" y1="{yy}" x2="{W-mr+45}" y2="{yy}" stroke="{col}" stroke-width="2"/>')
            out.append(f'<text x="{W-mr+52}" y="{yy+4}" font-size="12" font-family="Arial">{name}</text>')
        gx, gy = sx(m["coverage"]), sy(1.0 - m["selective_acc"])
        out.append(f'<text x="{gx}" y="{gy+5}" font-size="24" text-anchor="middle" fill="#000">*</text>')
        out.append(f'<text x="{W-mr+52}" y="{mt + 20 + 5*22 + 4}" font-size="12" font-family="Arial">G3 natural</text>')
        out.append(f'<text x="{W-mr+20}" y="{mt + 20 + 6*22 + 4}" font-size="12" font-family="Arial">dashed: risk=10%</text>')
        out.append('</svg>')
        with open(os.path.join(a.out_dir, f"{ds}_risk_coverage.svg"), "w", encoding="utf-8") as f:
            f.write("\n".join(out))
        print("wrote", os.path.join(a.out_dir, f"{ds}_risk_coverage.svg"))


if __name__ == "__main__":
    main()
