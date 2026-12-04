"""Two-level bootstrap of the difference in macro AUROC between two training settings (the confidence intervals).

Statistic: delta = mean over the training runs (seeds) of a setting's macro AUROC - the same mean for the reference
setting (plain training), with a two-level bootstrap: the test records are resampled with replacement (the same
records for every run), then the runs of each setting are resampled with replacement; percentile 95% interval.
Resamples in which a scored class has no positive or no negative record are dropped.

Input: erm_d (the reference runs) and met_d (the runs of the setting), lists with one dict per run that maps a metric
key to (y, s, all_classes, classes): the binary labels y (N, C) and scores s (N, C) of the N test records over the
run's C model classes all_classes, and the scored classes, whose mean AUROC is the macro AUROC. Every run must hold
the same records in the same order.

    from ecgfp.bootstrap import two_level
    delta, (lo, hi) = two_level(plain_runs, setting_runs, "georgia")

per_class and two_level are copied unchanged from the project's analysis code.
"""
import numpy as np

from ecgfp.metrics import auroc

N_BOOT = 1000


def per_class(y, s, allc, cls, idx=None):
    j = [allc.index(c) for c in cls]
    y, s = (y, s) if idx is None else (y[idx], s[idx])
    return auroc(y[:, j], s[:, j])


def two_level(erm_d, met_d, key, seed=0):
    """-> (Δ point, [lo, hi]) of mean_seeds(method) - mean_seeds(ERM) for one metric."""
    runs = erm_d + met_d
    y, _, _, cls = runs[0][key]
    for d in runs:
        assert np.array_equal(d[key][0], y)
    rng = np.random.default_rng(seed)
    n, ne = len(y), len(erm_d)
    m = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        row = [per_class(d[key][0], d[key][1], d[key][2], cls, i).mean() for d in runs]
        m.append(row)
    m = np.array(m)  # (N_BOOT, runs); NaN if a class lost all positives in the resample
    m = m[np.isfinite(m).all(axis=1)]
    se = rng.integers(0, ne, (len(m), ne))
    sm = rng.integers(0, len(met_d), (len(m), len(met_d)))
    rows = np.arange(len(m))[:, None]
    delta = m[:, ne:][rows, sm].mean(1) - m[:, :ne][rows, se].mean(1)
    full = [per_class(*d[key]).mean() for d in runs]
    return float(np.mean(full[ne:]) - np.mean(full[:ne])), [float(np.percentile(delta, 2.5)),
                                                             float(np.percentile(delta, 97.5))]
