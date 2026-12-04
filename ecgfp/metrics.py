"""Multi-label metrics: per-class AUROC / AUPRC, macro averages and a record bootstrap.

y: (N, C) binary labels, s: (N, C) scores. A class without positives or without negatives
has no AUROC (NaN); macro averages are taken over the classes passed in, so callers choose
the class list explicitly.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


def auroc(y, s):
    """Per-class AUROC via the Mann-Whitney U statistic with average ranks for ties (= sklearn)."""
    y, s = np.asarray(y, dtype=bool), np.asarray(s, dtype=np.float64)
    n_pos = y.sum(axis=0)
    n_neg = len(y) - n_pos
    ranks = rankdata(s, axis=0)
    u = np.where(y, ranks, 0.0).sum(axis=0) - n_pos * (n_pos + 1) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = u / (n_pos * n_neg)
    return np.where((n_pos > 0) & (n_neg > 0), auc, np.nan)


def auprc(y, s):
    """Per-class average precision (sklearn's step-wise AUPRC); NaN if a class has no positives."""
    y, s = np.asarray(y, dtype=bool), np.asarray(s, dtype=np.float64)
    return np.array([average_precision_score(y[:, c], s[:, c]) if y[:, c].any() else np.nan
                     for c in range(y.shape[1])])


def bootstrap_macro_auroc(y, s, n_boot=1000, seed=0, level=0.95):
    """Percentile CI of macro-AUROC over `n_boot` record resamples (with replacement).

    Resamples in which any class has no positives or no negatives are skipped and counted.
    The RNG is drawn for every resample, skipped or not, so results depend only on `seed`.
    """
    y, s = np.asarray(y, dtype=bool), np.asarray(s, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n, vals, skipped = len(y), [], 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        n_pos = y[idx].sum(axis=0)
        if ((n_pos == 0) | (n_pos == n)).any():
            skipped += 1
            continue
        vals.append(auroc(y[idx], s[idx]).mean())
    q = 100 * (1 - level) / 2
    lo, hi = np.percentile(vals, [q, 100 - q]) if vals else (np.nan, np.nan)
    return dict(lo=float(lo), hi=float(hi), n_boot=n_boot, n_valid=len(vals), n_skipped=skipped,
                seed=seed, level=level)


def class_metrics(y, s, classes, n_boot=1000, seed=0):
    """Per-class and macro AUROC / AUPRC for one set and one class list, plus the bootstrap CI."""
    a, p = auroc(y, s), auprc(y, s)
    per_class = {c: dict(auroc=float(a[i]), auprc=float(p[i]), n_pos=int(np.sum(y[:, i])))
                 for i, c in enumerate(classes)}
    return dict(n=int(len(y)), classes=list(classes), macro_auroc=float(np.mean(a)),
                macro_auprc=float(np.mean(p)), per_class=per_class,
                macro_auroc_ci=bootstrap_macro_auroc(y, s, n_boot=n_boot, seed=seed))
