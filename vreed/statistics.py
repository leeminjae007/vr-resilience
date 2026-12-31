"""Condition comparisons for one graph type, frequency band, attack and metric.

Inputs map each valence to an array of shape (trials, removal steps), with
the intact network in column zero. The original pointwise analysis treats
trials as independent and does not model repeated trials within participants.
"""

from itertools import combinations
from warnings import warn

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import trapezoid


VALENCES = ("Positive", "Neutral", "Negative")
PAIRS = tuple(combinations(range(len(VALENCES)), 2))


def _arrays(curves):
    if set(curves) != set(VALENCES):
        raise ValueError(f"Expected curves for {VALENCES}")
    arrays = [np.asarray(curves[key], dtype=float) for key in VALENCES]
    if any(x.ndim != 2 or not x.shape[0] or x.shape[1] < 2 for x in arrays):
        raise ValueError("Expected one or more trials and at least two steps per condition")
    if len({x.shape[1] for x in arrays}) != 1:
        raise ValueError("All conditions must use the same number of steps")
    return arrays


def _welch(n, means, variances):
    """Welch's F and upper-tail probability from group summary statistics."""
    k = len(n)
    w = n / variances
    center = np.average(means, weights=w)
    correction = np.sum((1 - w / w.sum()) ** 2 / (n - 1)) / (k**2 - 1)
    f = (w @ (means - center) ** 2) / ((k - 1) * (1 + 2 * (k - 2) * correction))
    return f, stats.f.sf(f, k - 1, 1 / (3 * correction))


def _games_howell(n, means, variances):
    """Studentized range probabilities using pair-specific Welch degrees of freedom."""
    v = variances / n
    p = []
    for i, j in PAIRS:
        df = (v[i] + v[j]) ** 2 / (v[i] ** 2 / (n[i] - 1) + v[j] ** 2 / (n[j] - 1))
        q = abs(means[i] - means[j]) / np.sqrt((v[i] + v[j]) / 2)
        p.append(stats.studentized_range.sf(q, len(n), df))
    return p


def stepwise_tests(curves):
    """Test across trials at each step, following the resilience notebook.

    Run Games–Howell only for Welch p < .05. Benjamini–Hochberg correction
    covers just the three Games–Howell probabilities at that step. Missing
    values are omitted stepwise. A constant group or fewer than two finite
    values in a group leaves the step undefined. Untested p values are NaN.
    """
    arrays = _arrays(curves)
    rows = []
    for step in range(arrays[0].shape[1]):
        groups = [x[np.isfinite(x[:, step]), step] for x in arrays]
        n = np.array([len(g) for g in groups])
        f = p = np.nan
        gh = adjusted = [np.nan] * len(PAIRS)
        if n.min() >= 2 and all(np.ptp(g) > 0 for g in groups):
            means = np.array([g.mean() for g in groups])
            variances = np.array([g.var(ddof=1) for g in groups])
            f, p = _welch(n, means, variances)
            if p < 0.05:
                gh = _games_howell(n, means, variances)
                adjusted = stats.false_discovery_control(gh, method="bh")
        for (i, j), raw_p, adj_p in zip(PAIRS, gh, adjusted):
            rows.append((step, VALENCES[i], VALENCES[j], f, p, raw_p, adj_p))
    return pd.DataFrame(
        rows,
        columns=["step", "first", "second", "welch_f", "p_anova", "p_games_howell", "p_fdr"],
    )


def _mean_aucs(x, ids, blocks):
    axis = np.linspace(0, 100, x.shape[1])
    if blocks is not None:
        if not isinstance(blocks, int) or not 2 <= blocks <= len(x):
            raise ValueError("legacy_blocks must be between 2 and the smallest trial count")
        auc = trapezoid(np.nan_to_num(x), axis, axis=1)
        edges = (np.arange(blocks + 1) * (len(auc) / blocks)).astype(int)
        return pd.Series([auc[a:b].mean() for a, b in zip(edges, edges[1:])])

    ids = np.asarray(ids, dtype=object)
    if ids.shape != (len(x),) or pd.isna(ids).any() or any(not str(i).strip() for i in ids):
        raise ValueError("Supply one nonmissing participant ID per trial")
    auc = trapezoid(x, axis, axis=1)
    valid = np.isfinite(auc)
    return pd.Series(auc[valid], index=ids[valid]).groupby(level=0, sort=False).mean()


def auc_effects(curves, participants=None, *, legacy_blocks=None):
    """Return signed paired d_z and approximate t-based 95% intervals.

    Supply participant IDs in trial order, keyed by the same valences as
    curves. Integrate each trial over the original normalized 0–100 axis,
    average AUCs within participant and pair on ID separately per contrast.
    An entirely NaN final column (one-node efficiency) is treated as zero.
    Other incomplete curves are omitted. Fewer than two matched IDs or
    zero variance of differences yields an undefined effect and interval.

    To check the archived script only, omit participants and explicitly set
    legacy_blocks=19. That script replaced NaNs by zero and grouped contiguous
    trial rows into approximately equal blocks independently in each condition.
    The resulting pairs are block positions, not verified participants.
    """
    arrays = _arrays(curves)
    if legacy_blocks is not None:
        if participants is not None:
            raise ValueError("Choose either participant IDs or legacy blocks")
        warn(
            "Legacy AUC estimates pair trial blocks by position, without participant IDs.",
            UserWarning,
            stacklevel=2,
        )
        grouping = "legacy_blocks"
    else:
        if participants is None or set(participants) != set(VALENCES):
            raise ValueError("Participant IDs are required for every condition")
        grouping = "participant"
        if all(np.isnan(x[:, -1]).all() for x in arrays):
            arrays = [np.column_stack((x[:, :-1], np.zeros(len(x)))) for x in arrays]

    aucs = [
        _mean_aucs(x, participants[key] if participants is not None else None, legacy_blocks)
        for key, x in zip(VALENCES, arrays)
    ]
    rows = []
    for i, j in PAIRS:
        left, right = aucs[i].align(aucs[j], join="inner")
        diff = left - right
        n = len(diff)
        dz = half_width = np.nan
        if n >= 2 and diff.std(ddof=1) > 0:
            dz = diff.mean() / diff.std(ddof=1)
            half_width = stats.t.ppf(0.975, n - 1) * np.sqrt((1 + dz**2 / 2) / n)
        rows.append(
            (
                VALENCES[i],
                VALENCES[j],
                grouping,
                n,
                left.mean(),
                right.mean(),
                dz,
                dz - half_width,
                dz + half_width,
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "first",
            "second",
            "grouping",
            "n_pairs",
            "mean_auc_first",
            "mean_auc_second",
            "d_z",
            "ci_low",
            "ci_high",
        ],
    )
