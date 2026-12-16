"""Metrics for MSA-SCL: Acc / Macro-F1, ECE, temperature scaling, T1-T4 error types,
risk-coverage, evidence Jaccard, statistical tests."""
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

STOPWORDS = set("""a an the and or but if then of to in on for with without is are was were be been being it its this that
these those i you he she they we my your his her their our me him them us do does did not no yes very really so as at by from
""".split())


def classification_metrics(y_true, y_pred, n_classes=3):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return dict(
        acc=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
    )


def confusion(y_true, y_pred, n_classes=3):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= p < n_classes:
            cm[t, p] += 1
    return cm.tolist()


def ece(confs, correct, n_bins=15):
    """Expected Calibration Error (Guo et al. 2017)."""
    confs = np.asarray(confs, dtype=float)
    correct = np.asarray(correct, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e, mce, total = 0.0, 0.0, len(confs)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (confs > lo) & (confs <= hi)
        if m.sum() == 0:
            continue
        gap = abs(correct[m].mean() - confs[m].mean())
        e += gap * m.sum() / total
        mce = max(mce, gap)
    return float(e), float(mce)


def fit_temperature(logits, labels, max_iter=100):
    """Temperature scaling fitted with LBFGS on a validation set. Returns float T."""
    logits = torch.as_tensor(np.asarray(logits), dtype=torch.float32)
    labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    T = nn.Parameter(torch.ones(1) * 1.0)
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / T, labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.detach().clamp(min=1e-2))


def type_distribution(correct_I, correct_R):
    """T1: both correct; T2: I correct, R wrong; T3: I wrong, R correct; T4: both wrong.

    Under the consistency event C (same label in both rounds) only T1 or T4 can occur, hence
    P(err | C) = P(T4) / (P(T1) + P(T4)) provided errors are (positively) correlated.
    """
    correct_I = np.asarray(correct_R, dtype=bool) if False else np.asarray(correct_I, dtype=bool)
    correct_R = np.asarray(correct_R, dtype=bool)
    n = len(correct_I)
    t1 = int(np.sum(correct_I & correct_R))
    t2 = int(np.sum(correct_I & ~correct_R))
    t3 = int(np.sum(~correct_I & correct_R))
    t4 = int(np.sum(~correct_I & ~correct_R))
    p_err_given_consistent = t4 / (t1 + t4) if (t1 + t4) else float("nan")
    p_err_independent = (t2 + t4) / n * (t3 + t4) / n
    return dict(n=n, T1=t1, T2=t2, T3=t3, T4=t4,
                T1_rate=t1 / n, T2_rate=t2 / n, T3_rate=t3 / n, T4_rate=t4 / n,
                p_err_given_consistent=p_err_given_consistent,
                p_err_if_independent=float(p_err_independent),
                revision_fix_rate=t3 / max(t3 + t4, 1),
                revision_break_rate=t2 / max(t1 + t2, 1))


def chi_square_error_assoc(correct_I, correct_R):
    """Chi-square test of the association between errors of the two rounds."""
    from scipy.stats import chi2_contingency
    ci = np.asarray(correct_I, dtype=bool)
    cr = np.asarray(correct_R, dtype=bool)
    table = np.array([[np.sum(ci & cr), np.sum(ci & ~cr)], [np.sum(~ci & cr), np.sum(~ci & ~cr)]])
    try:
        chi2, p, dof, _ = chi2_contingency(table, correction=False)
        return dict(chi2=float(chi2), p_value=float(p), dof=int(dof), table=table.tolist())
    except ValueError:  # zero expected frequency in a cell (small / degenerate samples)
        return dict(chi2=None, p_value=None, dof=1, table=table.tolist(), note="degenerate contingency table")


def risk_coverage(confs, correct, coverages=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    """Selective-classification risk at several coverage levels (thresholds chosen by confidence)."""
    confs = np.asarray(confs, dtype=float)
    correct = np.asarray(correct, dtype=float)
    order = np.argsort(-confs)
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(confs))))
        out[f"risk@{c:.1f}"] = float(1.0 - correct[order[:k]].mean())
    return out


def coverage_at_risk(confs, correct, target_risk=0.1):
    """Highest coverage achievable with conditional risk <= target (threshold chosen on this set)."""
    confs = np.asarray(confs, dtype=float)
    correct = np.asarray(correct, dtype=float)
    order = np.argsort(-confs)
    best = 0.0
    for k in range(1, len(confs) + 1):
        if 1.0 - correct[order[:k]].mean() <= target_risk:
            best = k / len(confs)
        else:
            break
    return float(best)


def evidence_tokens(text):
    words = re.findall(r"[a-z']+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


def evidence_jaccard(a, b):
    """Word-level Jaccard similarity between two evidence strings (stopwords removed)."""
    ea, eb = evidence_tokens(a or ""), evidence_tokens(b or "")
    if not ea and not eb:
        return 1.0
    return len(ea & eb) / len(ea | eb)


def bootstrap_ci(values, stat=np.mean, n_boot=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    stats = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(n_boot)]
    return [float(np.percentile(stats, 100 * alpha / 2)), float(np.percentile(stats, 100 * (1 - alpha / 2)))]


def mcnemar_test(correct_a, correct_b):
    """Exact McNemar test (binomial) on paired correctness vectors."""
    from scipy.stats import binomtest
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if (n01 + n10) else 1.0
    return dict(n01=n01, n10=n10, p_value=float(p))


def paired_t_test(scores_a, scores_b):
    from scipy.stats import ttest_rel
    t, p = ttest_rel(np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float))
    return dict(t=float(t), p_value=float(p))
