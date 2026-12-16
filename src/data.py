"""MOSI data loading for MSA-SCL.

The MMSA-format MOSI/MOSEI pickles contain speaker-independent
train / valid / test splits with: raw_text, audio (50x5), vision (50x20), text (50x768 BERT features),
text_bert (3x50), annotations, classification_labels, regression_labels, id ("<video_id>$_$<clip>").
"""
import os
import pickle
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from utils import project_path

LABEL_NAMES = ["Negative", "Neutral", "Positive"]
BINARY_TASKS = {
    # MMSA-standard binary sentiment settings; maps 3-class label -> binary label (0/1).
    # Third element: word-level aliases - the model may still answer with 3-class vocabulary
    # (e.g. "Positive" under neg-vs-nonneg); these map such words to the binary label.
    "neg_vs_nonneg": (lambda y: int(y != 0), ["Negative", "non-Negative"],
                      {"positive": 1, "neutral": 1, "non-negative": 1}),
    "pos_vs_nonpos": (lambda y: int(y == 2), ["non-Positive", "Positive"],
                      {"negative": 0, "neutral": 0, "non-positive": 0}),
}


def apply_binary(records, task):
    """Merge Neutral into the negative side (neg_vs_nonneg) or the positive side (pos_vs_nonpos)."""
    if not task:
        return records
    f, names = BINARY_TASKS[task][:2]
    out = []
    for r in records:
        y = f(r["label"])
        r = dict(r, label=y, label_name=names[y], binary_task=task)
        out.append(r)
    return out


def infer_feature_dims(records):
    """Audio / vision feature dims (MOSI 5/20, MOSEI 74/35) - inferred from the data itself."""
    return dict(audio_dim=int(records[0]["audio"].shape[-1]), vision_dim=int(records[0]["vision"].shape[-1]))


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple, np.ndarray)) else [x]


def _infer_label_map(annotations, labels):
    """Map integer label -> most frequent annotator string (robust to 0/1/2 vs other encodings)."""
    votes = defaultdict(Counter)
    for anns, y in zip(annotations, labels):
        for a in _as_list(anns):
            votes[int(y)][str(a).strip()] += 1
    return {k: v.most_common(1)[0][0] for k, v in votes.items()}


def label_from_regression(r):
    """MOSI convention: r < 0 -> Negative, r == 0 -> Neutral, r > 0 -> Positive."""
    return 0 if r < 0 else (1 if r == 0 else 2)


def load_mosi(pkl_path, binary_task=None):
    """Load MOSI/MOSEI (MMSA-format pkl). binary_task optionally merges Neutral into one side
    (neg_vs_nonneg / pos_vs_nonpos) for the MMSA-standard binary settings."""
    pkl_path = project_path(pkl_path)
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)
    splits = {}
    for split in ("train", "valid", "test"):
        d = raw[split]
        n = len(d["raw_text"])
        lmap = _infer_label_map(d["annotations"], d["classification_labels"])
        recs = []
        for i in range(n):
            vid, clip = str(d["id"][i]).split("$_$")
            anns = [str(a) for a in _as_list(d["annotations"][i])]
            y = int(d["classification_labels"][i])
            yname = lmap.get(y, LABEL_NAMES[y] if 0 <= y < 3 else str(y))
            r = float(d["regression_labels"][i])
            recs.append(dict(
                id=str(d["id"][i]), video_id=vid, clip_id=clip,
                text=str(d["raw_text"][i]),
                label=y, label_name=yname, regression=r,
                annotations=anns,
                ann_agreement=float(sum(a.strip() == yname for a in anns) / len(anns)) if anns else 1.0,
                text_feat=np.asarray(d["text"][i], dtype=np.float32),
                audio=np.asarray(d["audio"][i], dtype=np.float32),
                vision=np.asarray(d["vision"][i], dtype=np.float32),
                text_bert=np.asarray(d["text_bert"][i], dtype=np.int64),
            ))
        splits[split] = apply_binary(recs, binary_task)
    # speaker independence check: the official MOSI split must not share videos/speakers across splits
    vids = {s: {r["video_id"] for r in recs} for s, recs in splits.items()}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap = vids[a] & vids[b]
        print(f"[data] {a}/{b} video overlap = {len(overlap)} ({len(vids[a])} / {len(vids[b])} videos)")
        if overlap:
            print(f"[data] WARNING: speaker leakage between {a} and {b}: {sorted(overlap)[:5]}")
    # sanity check against regression labels
    for split, recs in splits.items():
        agree = np.mean([label_from_regression(r["regression"]) == r["label"] for r in recs])
        print(f"[data] {split}: n={len(recs)} label/regression agreement={agree:.3f} "
              f"class dist={dict(Counter(r['label_name'] for r in recs))}")
    return splits


def export_json(splits, out_path):
    """Export lightweight records (no features) for inspection / LLaVA stage."""
    out = {s: [{k: v for k, v in r.items() if k not in ("text_feat", "audio", "vision", "text_bert")}
               for r in recs] for s, recs in splits.items()}
    import json
    p = project_path(out_path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return p


class MosiFeatureDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        return dict(text=torch.from_numpy(r["text_feat"]), audio=torch.from_numpy(r["audio"]),
                    vision=torch.from_numpy(r["vision"]), label=r["label"], reg=r["regression"])


def make_loader(records, batch_size, shuffle):
    return DataLoader(MosiFeatureDataset(records), batch_size=batch_size, shuffle=shuffle, num_workers=0)


def frame_path(record, frames_dir="data/frames"):
    """Optional key-frame image for LLaVA (data/frames/<video_id>_<clip>.jpg). Returns None if missing."""
    for ext in (".jpg", ".png"):
        p = project_path(os.path.join(frames_dir, f"{record['video_id']}_{record['clip_id']}{ext}"))
        if os.path.exists(p):
            return p
    return None
