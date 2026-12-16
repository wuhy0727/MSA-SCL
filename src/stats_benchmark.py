"""Full-coverage paired significance tests and bootstrap CIs for the IJCNN benchmark."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M

# The SPECS below mirror the run layout used for the paper. Edit the paths to
# point at your own test output JSON files before running.
MAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BR = MAIN

SPECS = {
    "mosi": {
        "G1": os.path.join(MAIN, r"runs\2026-12-15\182931_p0_p0_mosi_g1\outputs\G1_test.json"),
        "G2": os.path.join(MAIN, r"runs\2026-12-15\184227_p0_p0_mosi_g2\outputs\G2_test.json"),
        "G3": os.path.join(MAIN, r"runs\2026-12-15\184227_p0_p0_mosi_g2\outputs\G3_test.json"),
        "SFT": os.path.join(MAIN, r"runs\2026-12-15\185047_p0_p0_mosi_sft_conf\outputs\G4sft_G1_test.json"),
        "DPO": os.path.join(MAIN, r"runs\2026-12-15\185833_p0_p0_mosi_dpo_nobos\outputs\G4dpo_nobos_G1_test.json"),
        "BERT": os.path.join(MAIN, r"runs\2026-12-15\181426_textbert_bert_bert-base-uncased\outputs\text_bert_seed0_test.json"),
        "Expert": os.path.join(MAIN, r"runs\2026-12-15\184227_p0_p0_mosi_g2\outputs\G3prime_test.json"),
    },
    "mosei": {
        "G1": os.path.join(MAIN, r"runs\2026-12-15\193149_p0_p0_mosei_g1\outputs\G1_test.json"),
        "G2": os.path.join(MAIN, r"runs\2026-12-16\093349_p0_p0_mosei_g2\outputs\G2_test.json"),
        "G3": os.path.join(MAIN, r"runs\2026-12-16\093349_p0_p0_mosei_g2\outputs\G3_test.json"),
        "SFT": os.path.join(MAIN, r"runs\2026-12-16\155327_p0_p0_mosei_sft1\outputs\G4sft_mosei1_G1_test.json"),
        "DPO": os.path.join(MAIN, r"runs\2026-12-15\202847_p0_p0_mosei_dpo_nobos_short\outputs\G4dpo_mosei_nobos_G1_test.json"),
        "BERT": os.path.join(BR, r"runs\2026-12-16\182119_textbert_ijcnn_bert_mosei\outputs\text_bert_seed0_test.json"),
        "Expert": os.path.join(MAIN, r"runs\2026-12-16\093349_p0_p0_mosei_g2\outputs\G3prime_test.json"),
    },
}


def load_pred(name, path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    y = np.array([int(o["gold"]) for o in d])
    if name == "BERT":
        pred = np.array([int(o["pred"]) for o in d])
    elif name == "Expert":
        pred = np.array([int(o["arbiter"]["label"]) for o in d])
    else:
        pred = np.array([int(o["final"]) for o in d])
    return y, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="runs/2026-12-16/190800_stats")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    all_out = {}
    for ds, specs in SPECS.items():
        data = {name: load_pred(name, path) for name, path in specs.items()}
        y = next(iter(data.values()))[0]
        correct = {name: (pred == y) for name, (_, pred) in data.items()}
        accs = {}
        for name, c in correct.items():
            accs[name] = dict(acc=float(c.mean()), ci95=M.bootstrap_ci(c.astype(float)))
        pairs = [("G1", "G2"), ("SFT", "DPO"), ("SFT", "BERT"), ("BERT", "Expert"), ("G1", "SFT")]
        tests = {f"{x}_vs_{y2}": M.mcnemar_test(correct[x], correct[y2]) for x, y2 in pairs}
        all_out[ds] = dict(accuracy=accs, mcnemar=tests)
    with open(os.path.join(a.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(all_out, f, ensure_ascii=False, indent=2)
    lines = ["# Full-coverage significance tests (test)", ""]
    for ds, r in all_out.items():
        lines += [f"## {ds.upper()}", "", "| method | Acc | 95% bootstrap CI |", "|---|---|---|"]
        for name, v in r["accuracy"].items():
            lines.append(f"| {name} | {v['acc']:.4f} | [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] |")
        lines += ["", "| pair | n01 / n10 | exact McNemar p |", "|---|---|---|"]
        for name, v in r["mcnemar"].items():
            lines.append(f"| {name} | {v['n01']}/{v['n10']} | {v['p_value']:.4g} |")
        lines.append("")
    with open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
