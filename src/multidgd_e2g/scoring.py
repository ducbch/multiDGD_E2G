"""Score perturbation deltas into enhancer-gene link statistics.

Setup. For a silenced feature f with candidate targets T_f, row f of D holds delta_j for
every response feature j (see perturbation.py). Each candidate j in T_f is tested against a
background sample B of n_bg response features drawn from outside T_f:

  - Matched background (default). Response features are split into quantile bins of
    log(p0), where p0_j is the baseline predicted share of j, a proxy for accessibility. B
    is drawn from j's own bin, widened to neighbouring bins until enough non-candidates are
    available. This removes the dependence of delta on baseline accessibility. It is similar
    in spirit to the background-peak matching in Signac LinkPeaks and FigR, which match on
    GC content and accessibility; here the match is on accessibility only.
  - Random background. B is one random sample of non-candidates, shared by every target of
    f.

Statistics. With m and s the mean and standard deviation (ddof = 1) of {delta_b : b in B},

    z_j = (m - delta_j) / s,

so an activating link (silencing the gene lowers the peak, delta_j < 0) has z_j > 0. z is
descriptive only and is not converted to a p-value through the normal distribution: the
background deltas are leptokurtic (excess kurtosis up to about 3.5 in real runs), and a
normal-tail p-value then understates the tail probability by one to two orders of magnitude
at large z.

The one-sided p-value is P(delta_B <= delta_j), estimated from B without a parametric model
for the bulk (see _tail_pvalue): the add-one empirical tail proportion, extended beyond its
resolution limit 1 / (n_bg + 1) by a peaks-over-threshold Generalized Pareto fit with
L-moment estimates (Hosking and Wallis 1987). The two-sided p-value is
2 * min(lower tail, upper tail), capped at 1. Benjamini-Hochberg FDR is applied across all
tested pairs in records_to_p2g.

Scoring runs on the CPU from cached deltas, so changing the background, n_bg or the number
of bins does not require rerunning the perturbation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12


def _gpd_sf(y, xi, sigma):
    """Survival function P(Y > y) of a Generalized Pareto distribution, for y >= 0.

    Uses the convention in which shape xi > 0 gives a heavy (Pareto-type) tail:
    P(Y > y) = (1 + xi * y / sigma)^(-1 / xi), with the limit exp(-y / sigma) as xi -> 0,
    and 0 beyond the upper endpoint -sigma / xi when xi < 0.
    """
    if sigma <= 0:
        return 0.0
    if abs(xi) < 1e-8:
        return float(np.exp(-y / sigma))
    val = 1.0 + xi * y / sigma
    if val <= 0:
        return 0.0
    return float(val ** (-1.0 / xi))


def _lmom_gpd(exceed):
    """L-moment estimates (xi, sigma) of a Generalized Pareto distribution with location 0.

    Following Hosking and Wallis (1987): from the ordered sample x_(1) <= ... <= x_(n), the
    unbiased probability-weighted moments are b0 = mean(x) and
    b1 = (1 / n) * sum_i [(i - 1) / (n - 1)] * x_(i), giving the first two L-moments
    l1 = b0 and l2 = 2 * b1 - b0. For the GPD, l1 = sigma / (1 - xi) and
    l2 = sigma / ((1 - xi) * (2 - xi)), so

        xi = 2 - l1 / l2,    sigma = l1 * (l1 / l2 - 1).

    xi follows the sign convention of _gpd_sf (xi > 0 is heavy-tailed); Hosking's shape
    parameter is k = -xi. Hosking and Wallis found these estimators more reliable than
    maximum likelihood for samples of a few hundred or fewer; here the fit uses a few dozen
    exceedances. Returns None when l2 <= 0 or sigma <= 0 (the latter means xi >= 1, where
    the mean is infinite and the L-moments do not exist).
    """
    x = np.sort(exceed)
    n = x.size
    i = np.arange(1, n + 1, dtype=np.float64)
    b0 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    l1, l2 = b0, 2.0 * b1 - b0
    if l2 <= 0:
        return None
    xi = 2.0 - l1 / l2
    sigma = l1 * (l1 / l2 - 1.0)
    if sigma <= 0:
        return None
    return xi, sigma


def _tail_pvalue(bg, x, tail_frac=0.1, min_exceed=30):
    """Upper-tail p-value P(X >= x) of x against the background sample bg.

    Let n = len(bg), u the (1 - tail_frac) sample quantile of bg, and N_u the number of
    exceedances bg > u.

      - If x <= u, or N_u < min_exceed, or the GPD fit fails, return the add-one empirical
        estimate p = (1 + #{b in bg : b >= x}) / (n + 1). It is never zero; its minimum is
        1 / (n + 1).
      - Otherwise fit a GPD to the exceedances {b - u : b > u} with _lmom_gpd and return the
        peaks-over-threshold estimate p = (N_u / n) * P_GPD(Y > x - u), which can go below
        1 / (n + 1) for extreme x.
      - If the fit is bounded (xi < 0) and x - u is at or beyond the fitted endpoint
        -sigma / xi, return the empirical estimate instead: a few dozen exceedances cannot
        support the claim that x is impossible.

    Lower-tail p-values are obtained by passing (-bg, -x).

    Parameters
    ----------
    bg : numpy.ndarray
        Background sample.
    x : float
        Observed value.
    tail_frac : float, optional
        Fraction of bg above the threshold u (default 0.1, i.e. u is the 90th percentile).
    min_exceed : int, optional
        Minimum N_u required to fit the GPD (default 30).

    Returns
    -------
    float
        The p-value; in the GPD branch it is clipped to [1e-300, 1].
    """
    n = bg.size

    def emp():
        return (np.count_nonzero(bg >= x) + 1) / (n + 1)

    thresh = np.quantile(bg, 1.0 - tail_frac)
    if x <= thresh:
        return emp()
    exceed = bg[bg > thresh] - thresh
    if exceed.size < min_exceed:
        return emp()
    fit = _lmom_gpd(exceed)
    if fit is None:
        return emp()
    xi, sigma = fit
    y = x - thresh
    if xi < 0 and y >= -sigma / xi:
        return emp()          # x - u at or beyond the fitted endpoint -sigma / xi
    tail_prob = exceed.size / n
    p = tail_prob * _gpd_sf(y, xi, sigma)
    return float(np.clip(p, 1e-300, 1.0))


def score_from_deltas(D, kept, p0, groups, resp_index, direction,
                      n_bg=500, seed=0, match_bg=True, n_bins=25, log=print):
    """Compute z-scores and one- and two-sided p-values for every candidate pair.

    For each kept silenced feature f and each candidate j in groups[f], a background sample
    B is drawn (see match_bg), and

        zscore          = (mean(delta_B) - delta_j) / sd(delta_B)     (ddof = 1)
        pvalue          = P(delta_B <= delta_j)                        (activating side)
        twosided_pvalue = min(1, 2 * min(P(delta_B <= delta_j), P(delta_B >= delta_j)))

    with both tail probabilities estimated by _tail_pvalue. sd(delta_B) is floored at 1e-12.

    Parameters
    ----------
    D : numpy.ndarray
        Deltas, shape (n_kept, n_response); row k belongs to kept[k].
    kept : list
        Silenced feature names, in the row order of D.
    p0 : numpy.ndarray
        Baseline predicted share of each response feature, shape (n_response,). Only used
        when match_bg is True.
    groups : dict
        Candidate targets T_f for each silenced feature f.
    resp_index : dict
        Maps each response feature name to its column in D.
    direction : str
        "gene2peak" or "peak2gene"; decides which name is the peak and which is the gene.
    n_bg : int, optional
        Background sample size |B| (default 500).
    seed : int, optional
        Seed for the background draws (default 0).
    match_bg : bool, optional
        If True (default), use the accessibility-matched background: response features are
        grouped into n_bins quantile bins of log(p0), and B is a random sample of n_bg
        non-candidates from j's own bin, widened symmetrically to neighbouring bins until at
        least n_bg non-candidates are available. This keeps a highly accessible promoter
        peak from being called a link just for being open. If False, B is a single random
        sample of n_bg non-candidates per silenced feature, shared by all its candidates.
        That is more sensitive, but its rankings favour highly accessible peaks; it is kept
        mainly for benchmarking.
    n_bins : int, optional
        Number of log(p0) quantile bins (default 25), capped at
        max(2, n_response // (2 * n_bg)) so that each bin holds at least about 2 * n_bg
        features.
    log : callable, optional
        Function used for progress messages (default print).

    Returns
    -------
    list of dict
        One record per pair, with keys peak, gene, delta, zscore, pvalue and
        twosided_pvalue.
    """
    n_resp = D.shape[1]
    rng = np.random.default_rng(seed)
    all_resp = np.arange(n_resp)

    if match_bg:
        lp0 = np.log(np.maximum(p0, 1e-30))
        n_bins = int(min(n_bins, max(2, n_resp // (2 * n_bg))))
        qs = np.quantile(lp0, np.linspace(0, 1, n_bins + 1))
        qs[0] -= 1e-9; qs[-1] += 1e-9
        peak_bin = np.clip(np.digitize(lp0, qs[1:-1]), 0, n_bins - 1)
        bin_members = [np.where(peak_bin == b)[0] for b in range(n_bins)]
        log(f"  accessibility-matched null: {n_bins} log-p0 bins")

    records = []
    for row, silenced in enumerate(kept):
        d = D[row]
        cis_names = groups[silenced]
        cis_idx = np.array([resp_index[t] for t in cis_names], dtype=int)

        if not match_bg:
            pool = np.setdiff1d(all_resp, cis_idx, assume_unique=False)
            k = min(n_bg, pool.size)
            bg_idx = rng.choice(pool, size=k, replace=False) if k > 0 else all_resp
            bgv_g = d[bg_idx]
            mu_g, sd_g = float(bgv_g.mean()), float(bgv_g.std(ddof=1))
            if sd_g < EPS:
                sd_g = EPS

        for t, j in zip(cis_names, cis_idx):
            delta = float(d[j])
            if match_bg:
                b = int(peak_bin[j]); w = 0
                cand = bin_members[b]
                while cand.size - cis_idx.size < n_bg and w < n_bins:
                    w += 1; lo = max(0, b - w); hi = min(n_bins, b + w + 1)
                    cand = np.concatenate([bin_members[bb] for bb in range(lo, hi)])
                cand = cand[~np.isin(cand, cis_idx)]
                if cand.size > n_bg:
                    cand = rng.choice(cand, size=n_bg, replace=False)
                bgv = d[cand]
                mu, sd = float(bgv.mean()), float(bgv.std(ddof=1))
                if sd < EPS:
                    sd = EPS
            else:
                bgv, mu, sd = bgv_g, mu_g, sd_g
            z = (mu - delta) / sd                 # descriptive only; not mapped to a p-value
            p1 = _tail_pvalue(-bgv, -delta)        # P(delta_B <= delta), via the upper tail of -delta
            p_hi = _tail_pvalue(bgv, delta)        # P(delta_B >= delta)
            p2 = min(1.0, 2.0 * min(p1, p_hi))
            peak, gene = (t, silenced) if direction == "gene2peak" else (silenced, t)
            records.append(dict(peak=peak, gene=gene, delta=delta,
                                zscore=z, pvalue=p1, twosided_pvalue=p2))
    return records


def bh_fdr(pvals):
    """Benjamini-Hochberg adjusted p-values.

    For ordered p-values p_(1) <= ... <= p_(m), the adjusted value is
    q_(i) = min over k >= i of (m / k) * p_(k), clipped to [0, 1]. Identical to R's
    p.adjust(method = "BH").

    Parameters
    ----------
    pvals : array_like
        Raw p-values.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values q, in the input order.
    """
    p = np.asarray(pvals, float)
    m = len(p)
    order = p.argsort()
    ranked = p[order]
    adj = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adj, 0, 1)
    return out


def records_to_p2g(records):
    """Build the final link table from scored records.

    Adds fdr and twosided_fdr (Benjamini-Hochberg over all pairs in records),
    score = -log10(max(pvalue, 1e-300)), link_dir = -sign(delta) (+1 activating, -1
    repressive, 0 when delta = 0), and the peak coordinates parsed from chr-start-end ids
    (a "chr" prefix is added when missing).

    Parameters
    ----------
    records : list of dict
        Output of score_from_deltas.

    Returns
    -------
    pandas.DataFrame
        Columns peak, peak_chr, peak_start, peak_end, gene, score, delta, zscore, pvalue,
        fdr, twosided_pvalue, twosided_fdr and link_dir.
    """
    df = pd.DataFrame.from_records(records)
    df["fdr"] = bh_fdr(df["pvalue"].values)
    df["twosided_fdr"] = bh_fdr(df["twosided_pvalue"].values)
    df["score"] = -np.log10(df["pvalue"].clip(lower=1e-300))
    df["link_dir"] = -np.sign(df["delta"]).astype(int)
    parts = df["peak"].str.split("-", n=2, expand=True)
    df["peak_chr"], df["peak_start"], df["peak_end"] = parts[0], parts[1].astype(int), parts[2].astype(int)
    if not df["peak_chr"].str.startswith("chr").all():
        df["peak_chr"] = "chr" + df["peak_chr"].str.replace("^chr", "", regex=True)
        df["peak"] = df["peak_chr"] + "-" + df["peak_start"].astype(str) + "-" + df["peak_end"].astype(str)
    cols = ["peak", "peak_chr", "peak_start", "peak_end", "gene", "score", "delta",
            "zscore", "pvalue", "fdr", "twosided_pvalue", "twosided_fdr", "link_dir"]
    return df[cols]
