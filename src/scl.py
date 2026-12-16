"""Self-correction logic: two-round generation, three-condition gate, heterogeneous arbitration,
DPO preference-pair construction (SelfCorSet) and output evaluation."""
from collections import Counter
import os

import numpy as np
import torch

import metrics as M
from llava import build_prompt, build_prompt_for, predict_records
from utils import load_json, log, project_path

PARTIAL_SAVE_EVERY = 400  # samples between two saves of a partial result file (about one minute on MOSEI)


def gate_decision(s_I, s_R, J, gcfg, ablations=()):
    """Confidence gate: keep the initial answer when it is confident and the revised answer is not.

    The old evidence-agreement condition (J >= tau_J) is disabled by default (gate.use_evidence=false):
    the model produced no evidence at all, so J was never a real evidence signal.  Set
    gate.use_evidence=true only for the legacy two-round experiments that force evidence output.
    """
    if "no_confidence" in ablations:
        s_I, s_R = 1.0, 0.0
    use_evidence = bool(gcfg.get("use_evidence", False))
    if not use_evidence or "no_jaccard" in ablations:
        J = 1.0
    return bool(s_I >= gcfg["tau_I"] and s_R < gcfg["tau_R"] and J >= gcfg["tau_J"])


class BaselineArbiter:
    """Heterogeneous arbiter: the Phase-0 feature-based model (different inductive bias from LLaVA),
    loaded on GPU only when needed and released afterwards (sequential_not_resident)."""

    def __init__(self, cfg, ckpt=None):
        from baseline import MulTSimple
        from utils import get_device
        self.device = get_device()
        self.model = MulTSimple(cfg["baseline"], cfg["data"]["num_classes"]).to(self.device)
        state = torch.load(project_path(ckpt or cfg["arbitration"]["ckpt"]), map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def judge(self, record):
        args = tuple(torch.from_numpy(record[k][None]).to(self.device) for k in ("text_feat", "audio", "vision"))
        p = torch.softmax(self.model(*args)[0].float(), -1)[0]
        return dict(label=int(p.argmax()), conf=float(p.max()))

    def free(self):
        self.model.to("cpu")
        torch.cuda.empty_cache()


class PartialState:
    """Per-sample inference results of one long split, saved to disk while it runs.

    When a run is interrupted (Ctrl+C, power loss, reboot), the next run that is given the same partial
    file resumes from the last saved sample instead of repeating hours of inference. The file only
    records the answers that are expensive to recompute; everything else is derived from them."""

    def __init__(self, path, records, keys, tag=""):
        self.path, self.dirty = path, 0
        ids = [r["id"] for r in records]
        self.state = dict(tag=tag, ids=ids, **{k: [None] * len(records) for k in keys})
        if path and os.path.exists(path):
            try:
                s = load_json(path)
            except Exception:  # a file cut in the middle of a write is simply ignored
                s = None
            if s and s.get("ids") == ids and s.get("tag") == tag:
                for k in keys:
                    if isinstance(s.get(k), list) and len(s[k]) == len(ids):
                        self.state[k] = s[k]
                n = sum(x is not None for x in self.state[keys[0]])
                log(f"[resume] {path}: {n}/{len(ids)} samples already done, continuing from there")
            else:
                log(f"[resume] {path} does not match this run (other samples / settings), starting over")

    def todo(self, key):
        return [i for i, x in enumerate(self.state[key]) if x is None]

    def sink(self, key, todo):
        """Callback for predict_records: store each finished batch (call-local index -> global index)."""
        def f(items):
            for j, x in items:
                self.state[key][todo[j]] = x
            self.dirty += len(items)
            if self.dirty >= PARTIAL_SAVE_EVERY:
                self.save()
        return f

    def save(self):
        self.dirty = 0
        if not self.path:
            return
        from utils import save_json
        tmp = self.path + ".tmp"
        save_json(self.state, tmp)
        os.replace(tmp, self.path)  # atomic: the partial file is never left half-written
        done = ", ".join(f"{k} {sum(x is not None for x in self.state[k])}/{len(self.state['ids'])}"
                         for k in self.state if k not in ("tag", "ids"))
        log(f"[resume] progress saved ({done}) -> {self.path}")


def run_two_rounds(model, proc, records, cfg, use_frames=None, resume_path=None):
    """G2: initial answer I -> critique/revise -> R; repeat up to max_turns while labels disagree.
    resume_path: optional file that receives the per-sample answers while the split runs (see PartialState)."""
    part = PartialState(resume_path, records, ("I", "R"), f"two_rounds|frames={bool(use_frames)}")
    I, R = part.state["I"], part.state["R"]
    todo = part.todo("I")
    if todo:
        for i, x in zip(todo, predict_records(model, proc, [records[i] for i in todo], cfg, "answer",
                                               use_frames=use_frames, sink=part.sink("I", todo))):
            I[i] = x
    part.save()
    todo = part.todo("R")
    if todo:
        for i, x in zip(todo, predict_records(model, proc, [records[i] for i in todo], cfg, "revise",
                                               prev_texts=[I[i]["text"] for i in todo], use_frames=use_frames,
                                               sink=part.sink("R", todo))):
            R[i] = x
    part.save()
    turns, max_turns = [2] * len(records), cfg["gate"]["max_turns"]
    idx = [i for i in range(len(records)) if R[i]["label"] != I[i]["label"]]
    while idx and max(turns[i] for i in idx) < max_turns:
        new = predict_records(model, proc, [records[i] for i in idx], cfg, "revise",
                              prev_texts=[R[i]["text"] for i in idx], use_frames=use_frames)
        for i, x in zip(idx, new):
            R[i], turns[i] = x, turns[i] + 1
        idx = [i for i in idx if R[i]["label"] != I[i]["label"]]
    return [dict(id=r["id"], gold=r["label"], gold_name=r["label_name"], text=r["text"],
                 ann_agreement=r["ann_agreement"], I=I[i], R=R[i], turns=turns[i])
            for i, r in enumerate(records)]


def finalize_g1(outputs):
    for o in outputs:
        o.update(final=o["I"]["label"], decision="single_turn", final_conf=o["I"]["conf"])
    return outputs


def finalize_g2(outputs):
    """G2 (consistency): output only when I == R; G2' (last answer): always output R."""
    for o in outputs:
        consistent = o["I"]["label"] == o["R"]["label"]
        o["consistent"] = consistent
        o.update(final=o["R"]["label"], decision="last_answer", final_conf=o["R"]["conf"],
                 final_consistent=o["I"]["label"] if consistent else -1)
    return outputs


def evidence_similarity(I, R):
    """Evidence agreement J between the two rounds.

    Preferred: word-level Jaccard of the two evidence texts. LLaVA often answers with a bare label
    (no evidence), in which case Jaccard is degenerate (empty == empty -> 1.0); we then fall back to the
    similarity of the two restricted label distributions, 1 - 0.5 * |p_I - p_R|_1.
    Returns (J, mode)."""
    if len(M.evidence_tokens(I["text"])) >= 3 and len(M.evidence_tokens(R["text"])) >= 3:
        return M.evidence_jaccard(I["text"], R["text"]), "jaccard"
    p, q = np.asarray(I["probs"]), np.asarray(R["probs"])
    return float(1.0 - 0.5 * np.abs(p - q).sum()), "label_prob"


def apply_g3(outputs, records, cfg, arbiter=None, ablations=()):
    """G3: one critique round + conjunction gate + arbitration (abstain when the arbiter agrees with neither).
    Ablation 'pure_arbitration' (G3'): skip the gate and arbitrate every sample."""
    # binary settings: the gate is label-independent (confidence + evidence), only the arbiter needs the setting
    for o, r in zip(outputs, records):
        J, j_mode = evidence_similarity(o["I"], o["R"])
        keep = gate_decision(o["I"]["conf"], o["R"]["conf"], J, cfg["gate"], ablations)
        if "pure_arbitration" in ablations:
            keep = False
        o["J"], o["J_mode"] = J, j_mode
        if keep:
            final, dec, conf = o["I"]["label"], "keep_I", o["I"]["conf"]
        elif "no_arbitration" in ablations or arbiter is None:
            final, dec, conf = o["R"]["label"], "output_R", o["R"]["conf"]
        else:
            a = arbiter.judge(r)
            o["arbiter"] = a
            if a["label"] == o["I"]["label"] == o["R"]["label"]:
                final, dec, conf = a["label"], "arbiter_both", a["conf"]
            elif a["label"] == o["I"]["label"]:
                final, dec, conf = o["I"]["label"], "arbiter_I", a["conf"]
            elif a["label"] == o["R"]["label"]:
                final, dec, conf = o["R"]["label"], "arbiter_R", a["conf"]
            else:
                final, dec, conf = -1, "abstain", 0.0
        o.update(final=final, decision=dec, final_conf=conf, kept_initial=keep)
    return outputs


def apply_temperature(outputs, T):
    """Recompute label confidence from the restricted-softmax probabilities with temperature T."""
    for o in outputs:
        for k in ("I", "R"):
            if k in o:
                p = np.asarray(o[k]["probs"]) ** (1.0 / T)
                p = p / p.sum()
                o[k]["probs_cal"] = p.tolist()
                # confidence is the probability of the label that was actually chosen, not the max
                o[k]["conf_cal"] = float(p[int(o[k]["label"])])
        decision = o.get("decision")
        if decision in ("single_turn", "keep_I", "arbiter_I", "arbiter_both"):
            key = "I"
        else:
            key = "R"
        if o.get("final", 0) < 0 or o.get("decision") == "abstain":
            o["final_conf_cal"] = 0.0  # abstentions must not look confident to ECE / risk-coverage
        elif key in o:
            o["final_conf_cal"] = o[key].get("conf_cal", o[key]["conf"])
    return outputs


def evaluate_outputs(outputs, calibrated=False):
    y = np.array([o["gold"] for o in outputs])
    p = np.array([o["final"] for o in outputs])
    correct = y == p
    conf_key = "final_conf_cal" if calibrated else "final_conf"
    conf = np.array([o.get(conf_key, o.get("final_conf", 0.0)) for o in outputs])
    C = int(max(int(y.max()), int(p.max()))) + 1  # number of classes in this setting
    label2name = {}
    for o in outputs:
        label2name.setdefault(int(o["gold"]), o.get("gold_name", "?"))
    disp = [label2name.get(i, f"class{i}") for i in range(C)]  # class display names (3-class or binary)
    m = M.classification_metrics(y, p, n_classes=C)
    e, mce = M.ece(conf, correct)
    out = dict(n=len(outputs), **m, acc_ci95=M.bootstrap_ci(correct.astype(float)),
               abstain_rate=float((p < 0).mean()), ece=e, mce=mce,
               risk_coverage=M.risk_coverage(np.where(conf > 0, conf, 0.0), correct))
    # selective-classification view: abstained samples are excluded, coverage / selective accuracy reported
    from sklearn.metrics import precision_recall_fscore_support
    accepted = p >= 0
    out["coverage"] = float(accepted.mean())
    out["selective_acc"] = float(correct[accepted].mean()) if accepted.any() else None
    out["selective_macro_f1"] = float(M.f1_score(y[accepted], p[accepted], labels=list(range(C)),
                                                  average="macro", zero_division=0)) if accepted.any() else None
    pr, rc, f1c, sup = precision_recall_fscore_support(y[accepted], p[accepted], labels=list(range(C)), zero_division=0)
    out["per_class"] = {disp[i]: dict(precision=float(pr[i]), recall=float(rc[i]), f1=float(f1c[i]), support=int(sup[i]))
                         for i in range(C)}
    out["confusion"] = M.confusion(y, p, n_classes=C)
    out["label_distribution"] = {disp[k]: int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    # supplementary binary view (Negative vs Positive, Neutral excluded) for the class-imbalance discussion
    if C == 3:
        nz = y != 1
        out["binary_acc_nonneutral"] = float(correct[nz].mean()) if nz.any() else None
        out["binary_macro_f1_nonneutral"] = float(M.f1_score(y[nz], p[nz], labels=[0, 2], average="macro", zero_division=0))
    if "R" in outputs[0]:
        ci = [o["I"]["label"] == o["gold"] for o in outputs]
        cr = [o["R"]["label"] == o["gold"] for o in outputs]
        cons = np.array([o["I"]["label"] == o["R"]["label"] for o in outputs])
        out.update(types=M.type_distribution(ci, cr), chi_square=M.chi_square_error_assoc(ci, cr),
                   consistency_rate=float(cons.mean()),
                   empirical_p_err_given_consistent=float(1 - correct[cons].mean()) if cons.any() else None,
                   avg_turns=float(np.mean([o["turns"] for o in outputs])),
                   I_acc=float(np.mean(ci)), R_acc=float(np.mean(cr)),
                   mean_J=float(np.mean([o["J"] for o in outputs])) if "J" in outputs[0] else None)
        if "final_consistent" in outputs[0]:
            fc = np.array([o["final_consistent"] for o in outputs])
            cov = fc >= 0
            out["g2_consistent_only"] = dict(coverage=float(cov.mean()),
                                             acc=float((fc[cov] == y[cov]).mean()) if cov.any() else None)
    if "decision" in outputs[0]:
        out["decisions"] = dict(Counter(o["decision"] for o in outputs))
        out["arbiter_agreement_rate"] = float(np.mean(
            [o["arbiter"]["label"] in (o["I"]["label"], o["R"]["label"]) for o in outputs if "arbiter" in o])) \
            if any("arbiter" in o for o in outputs) else None
    return out


def build_dpo_pairs(records, outputs, cfg, ablations=(), seed=0):
    """SelfCorSet: preference pairs from two-round answers on the training set.

    T2 (I correct, R wrong): chosen=I, rejected=R  (learn to *keep* a correct initial answer under critique)
    T3 (I wrong, R correct):  chosen=R, rejected=I  (learn to *correct*)
    T4 (both wrong):          chosen=gold rationale, rejected=I (down-sampled by t4_weight)
    CLT (confidence-oriented): keep T2 only if s_I>=tau_I, keep T3 only if s_R>=tau_R.
    NOTE: the local pkl stores one annotation string per utterance, so per-annotator agreement is
    always 1.0 in this project.  Annotation-agreement weighting was therefore a no-op and has been
    removed (P0, 2026-12-15).  Only the T4 down-sampling remains.
    """
    d, g, names = cfg["dpo"], cfg["gate"], cfg["data"]["label_names"]
    rng = np.random.default_rng(seed)
    pairs, stats = [], Counter()
    for r, o in zip(records, outputs):
        I, R, gold = o["I"], o["R"], o["gold"]
        ci, cr = I["label"] == gold, R["label"] == gold
        if ci and cr:
            stats["T1_skipped"] += 1
            continue
        if ci and not cr:
            t, chosen, rejected = "T2", I["text"], R["text"]
            if "no_clt" not in ablations and I["conf"] < g["tau_I"]:
                stats["T2_clt_filtered"] += 1
                continue
        elif cr:
            t, chosen, rejected = "T3", R["text"], I["text"]
            if "no_clt" not in ablations and R["conf"] < g["tau_R"]:
                stats["T3_clt_filtered"] += 1
                continue
        else:
            t = "T4"
            chosen, rejected = f"{names[gold]}. The statement expresses a clearly {names[gold].lower()} sentiment.", I["text"]
        if "invert_preference" in ablations and t == "T3":
            chosen, rejected = rejected, chosen
        if "random_preference" in ablations and rng.random() < 0.5:
            chosen, rejected = rejected, chosen
        w = 1.0  # no per-annotator agreement is available in the pkl; see docstring
        if t == "T4":
            w *= d["t4_weight"]
        if w < 1.0 and rng.random() > w:
            stats["t4_dropped"] += 1
            continue
        mode = d["prompt_mode"]
        if mode == "Q_only" or (mode == "mixed" and rng.random() < 0.5):
            prompt = build_prompt_for(r, cfg, "answer")
        else:
            prompt = build_prompt_for(r, cfg, "q_plus_i", prev=I["text"])
        pairs.append(dict(id=r["id"], type=t, prompt=prompt, chosen=chosen, rejected=rejected))
        stats[t] += 1
    return pairs, dict(stats)
