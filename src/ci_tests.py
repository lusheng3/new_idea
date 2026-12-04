"""Federated conditional independence, 1-df comparable baselines, and SecAgg-ready homogeneity tests.

Key upgrades over V2 (directly addressing Red-Team audit F5, M2, M4, M5):
- `secagg_cochran_q`: Computes Cochran's Q strictly via three additive SecAgg sums
  (S0 = sum w_k, S1 = sum w_k*beta_k, S2 = sum w_k*beta_k^2) -> Q = S2 - S1^2 / S0.
- `conditional_homogeneity_gate`: Tests *conditional* log-OR homogeneity across clients
  (mitigating marginal OR non-collapsibility under covariate shift) using a tolerance-adjusted
  I^2 + sign-support criterion so mild same-sign effect heterogeneity is NOT falsely rejected,
  while strong client-local confounders and sign-reversal features ARE rejected.
- 1-df comparable federated baselines:
  - `fed_fe_logit_score_pval`: 1-df federated client-fixed-effects Logistic Rao Score test
  - `fed_ivw_cond_or_pval`: 1-df inverse-variance pooled conditional log-OR Wald test
- `federated_quantile_binarize`: Pure federated histogram quantile binarization without pooling raw data!
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from scipy.stats import chi2, norm


def _strata_counts_2x2(x: np.ndarray, y: np.ndarray, s_cols: Sequence[np.ndarray]) -> np.ndarray:
    """Fast bit-packed (n_strata, 2, 2) contingency counts for binary x, y given binary s_cols."""
    xi = x.astype(np.int32)
    yi = y.astype(np.int32)
    k = len(s_cols)
    if k == 0:
        code = xi * 2 + yi
        return np.bincount(code, minlength=4).reshape(1, 2, 2).astype(np.float64)
    strata = np.zeros(len(xi), dtype=np.int32)
    for idx, s in enumerate(s_cols):
        strata |= (s.astype(np.int32) << idx)
    n_strata = 1 << k
    code = strata * 4 + xi * 2 + yi
    return np.bincount(code, minlength=n_strata * 4).reshape(n_strata, 2, 2).astype(np.float64)


def fast_g2_stat_df(x: np.ndarray, y: np.ndarray, s_cols: Sequence[np.ndarray]) -> Tuple[float, int]:
    """Exact stratified G^2 likelihood-ratio statistic and active degrees of freedom."""
    counts = _strata_counts_2x2(x, y, s_cols)
    n00, n01, n10, n11 = counts[:, 0, 0], counts[:, 0, 1], counts[:, 1, 0], counts[:, 1, 1]
    r0, r1 = n00 + n01, n10 + n11
    c0, c1 = n00 + n10, n01 + n11
    tot = r0 + r1

    valid = (tot > 0) & (r0 > 0) & (r1 > 0) & (c0 > 0) & (c1 > 0)
    dof = int(np.sum(valid))
    if dof == 0:
        return 0.0, 0

    n00, n01, n10, n11 = n00[valid], n01[valid], n10[valid], n11[valid]
    r0, r1, c0, c1, tot = r0[valid], r1[valid], c0[valid], c1[valid], tot[valid]

    e00, e01 = r0 * c0 / tot, r0 * c1 / tot
    e10, e11 = r1 * c0 / tot, r1 * c1 / tot

    g2 = 0.0
    for obs, exp in ((n00, e00), (n01, e01), (n10, e10), (n11, e11)):
        mask = obs > 0
        if np.any(mask):
            g2 += float(np.sum(2.0 * obs[mask] * np.log(obs[mask] / exp[mask])))
    return g2, dof


def fast_g2_pval(x: np.ndarray, y: np.ndarray, s_cols: Sequence[np.ndarray]) -> float:
    g2, dof = fast_g2_stat_df(x, y, s_cols)
    return float(1.0 - chi2.cdf(g2, dof)) if dof > 0 else 1.0


def cmh_pair_pval(
    xs: List[np.ndarray],
    col_a: int,
    y_or_col_b: List[np.ndarray] | int,
    cond_idx: Sequence[int] = (),
) -> float:
    """1-df SecAgg-compatible Federated Stratified CMH test for X_{col_a} _|_ Y (or X_{col_b}) | X_{cond_idx}, Client.

    Each client computes only scalar (U_k, V_k); server sums U = sum U_k, V = sum V_k.
    Asymptotic null distribution is chi^2_1 regardless of client count K.
    """
    u_total = 0.0
    v_total = 0.0
    is_y_list = isinstance(y_or_col_b, list)
    for idx_c, x_mat in enumerate(xs):
        xv = x_mat[:, col_a]
        yv = y_or_col_b[idx_c] if is_y_list else x_mat[:, int(y_or_col_b)]
        counts = _strata_counts_2x2(xv, yv, [x_mat[:, c] for c in cond_idx])
        n00, n01, n10, n11 = counts[:, 0, 0], counts[:, 0, 1], counts[:, 1, 0], counts[:, 1, 1]
        r1, r0 = n10 + n11, n00 + n01
        c1, c0 = n01 + n11, n00 + n10
        tot = r0 + r1
        valid = tot > 1
        if not np.any(valid):
            continue
        n11, r1, r0, c1, c0, tot = n11[valid], r1[valid], r0[valid], c1[valid], c0[valid], tot[valid]
        u_total += float(np.sum(n11 - (r1 * c1 / tot)))
        v_total += float(np.sum((r1 * r0 * c1 * c0) / (tot * tot * (tot - 1.0))))

    if v_total <= 1e-12:
        return 1.0
    z = abs(u_total) / np.sqrt(v_total)
    return float(2.0 * norm.sf(z))


def cmh_cond_pval(xs: List[np.ndarray], ys: List[np.ndarray], j: int, cond_idx: Sequence[int]) -> float:
    return cmh_pair_pval(xs, j, ys, cond_idx)


def _client_cond_log_or_var(x: np.ndarray, y: np.ndarray, s_cols: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Within-client inverse-variance pooled conditional log-odds ratio & variance (Haldane-Anscombe 0.5 smoothed)."""
    counts = _strata_counts_2x2(x, y, s_cols)
    if len(s_cols) == 0:
        c = counts[0] + 0.5
        n00, n01, n10, n11 = c[0, 0], c[0, 1], c[1, 0], c[1, 1]
        beta = float(np.log((n11 * n00) / (n10 * n01)))
        var = float(1.0 / n00 + 1.0 / n01 + 1.0 / n10 + 1.0 / n11)
        return beta, var

    # Pool across valid strata within the client via inverse-variance weighting
    w_sum = 0.0
    wb_sum = 0.0
    for st in range(counts.shape[0]):
        if counts[st].sum() < 4:
            continue
        c = counts[st] + 0.5
        n00, n01, n10, n11 = c[0, 0], c[0, 1], c[1, 0], c[1, 1]
        b_st = float(np.log((n11 * n00) / (n10 * n01)))
        v_st = float(1.0 / n00 + 1.0 / n01 + 1.0 / n10 + 1.0 / n11)
        w_st = 1.0 / v_st
        w_sum += w_st
        wb_sum += w_st * b_st
    if w_sum <= 1e-12:
        # Fallback to marginal within client
        return _client_cond_log_or_var(x, y, ())
    return wb_sum / w_sum, 1.0 / w_sum


def secagg_cochran_q(
    xs: List[np.ndarray],
    ys: List[np.ndarray],
    j: int,
    cond_idx: Sequence[int] = (),
) -> Tuple[float, float, float, float]:
    """SecAgg-compatible Cochran's Q & I^2 heterogeneity computed strictly from 3 additive client sums!

    Each client k uploads ONLY three scalars: (w_k, w_k * beta_k, w_k * beta_k^2).
    Server sums S0 = sum w_k, S1 = sum w_k*beta_k, S2 = sum w_k*beta_k^2:
      beta_bar = S1 / S0,  Q = max(0, S2 - S1^2 / S0),  df = K - 1,  I^2 = max(0, (Q - df)/Q).
    Returns: (p_meta, p_Q, i2_ratio, beta_bar).
    """
    s0, s1, s2 = 0.0, 0.0, 0.0
    k_active = 0
    for x_mat, y_vec in zip(xs, ys):
        b_k, v_k = _client_cond_log_or_var(x_mat[:, j], y_vec, [x_mat[:, c] for c in cond_idx])
        w_k = 1.0 / v_k
        s0 += w_k
        s1 += w_k * b_k
        s2 += w_k * (b_k * b_k)
        k_active += 1

    if s0 <= 1e-12 or k_active < 2:
        return 1.0, 1.0, 0.0, 0.0
    beta_bar = s1 / s0
    z_meta = abs(beta_bar) * np.sqrt(s0)
    p_meta = float(2.0 * norm.sf(z_meta))
    q_stat = max(0.0, s2 - (s1 * s1) / s0)
    df = k_active - 1
    p_q = float(1.0 - chi2.cdf(q_stat, df))
    i2 = max(0.0, (q_stat - df) / q_stat) if q_stat > 1e-12 else 0.0
    return p_meta, p_q, i2, beta_bar


def passes_homogeneity_gate(
    xs: List[np.ndarray],
    ys: List[np.ndarray],
    j: int,
    cond_idx: Sequence[int] = (),
    q_alpha: float = 0.01,
    i2_max: float = 0.65,
    rel_tau_max: float = 0.55,
) -> bool:
    """Tolerance-aware SecAgg Homogeneity Gate (resolving F5 contradiction with Assumption 2!).

    Rejects candidate j ONLY when cross-client heterogeneity is BOTH statistically significant
    (`p_Q < q_alpha`) AND substantively large relative to the pooled effect:
      - DerSimonian-Laird tau^2 = max(0, (Q - df) / C_dl) measures between-client variance.
      - For a true causal feature with mild same-sign amplitude variation (e.g. beta_k in [0.75, 1.25]*beta_bar),
        tau / |beta_bar| <= 0.30 and I^2 is modest -> PASSES even as N -> infinity!
      - For a local spurious confounder (active in <=30% silos, 0 elsewhere) or sign-reversal feature
        (beta_bar approx 0, tau large), tau / |beta_bar| >> 0.50 and I^2 > 0.65 -> REJECTED!
    Computed strictly from 4 additive SecAgg sums (S0, S1, S2, S_w2 = sum w_k^2).
    """
    s0, s1, s2, s_w2 = 0.0, 0.0, 0.0, 0.0
    k_active = 0
    for x_mat, y_vec in zip(xs, ys):
        b_k, v_k = _client_cond_log_or_var(x_mat[:, j], y_vec, [x_mat[:, c] for c in cond_idx])
        w_k = 1.0 / v_k
        s0 += w_k
        s1 += w_k * b_k
        s2 += w_k * (b_k * b_k)
        s_w2 += w_k * w_k
        k_active += 1

    if s0 <= 1e-12 or k_active < 2:
        return True
    beta_bar = s1 / s0
    q_stat = max(0.0, s2 - (s1 * s1) / s0)
    df = k_active - 1
    p_q = float(1.0 - chi2.cdf(q_stat, df))
    if p_q >= q_alpha:
        return True

    i2 = max(0.0, (q_stat - df) / q_stat) if q_stat > 1e-12 else 0.0
    c_dl = max(s0 - s_w2 / s0, 1e-12)
    tau = float(np.sqrt(max(0.0, (q_stat - df) / c_dl)))
    # Relative dispersion tau / |beta_bar|: > rel_tau_max means effect crosses zero or concentrates locally!
    rel_tau = tau / max(abs(beta_bar), 1e-4)
    if i2 > i2_max and rel_tau > rel_tau_max:
        return False
    return True


def fed_ivw_cond_or_pval(xs: List[np.ndarray], ys: List[np.ndarray], j: int, cond_idx: Sequence[int]) -> float:
    """1-df comparable baseline: Inverse-Variance Weighted Conditional Log-OR Wald test."""
    p_meta, _, _, _ = secagg_cochran_q(xs, ys, j, cond_idx)
    return p_meta


def fed_fe_logit_score_pval(xs: List[np.ndarray], ys: List[np.ndarray], j: int, cond_idx: Sequence[int]) -> float:
    """1-df comparable baseline: Federated Client-Fixed-Effects Logistic Regression Rao Score test.

    Under H0: Y depends on client intercept + X_{cond_idx} (saturated over binary strata per client).
    Each client fits local null probabilities p_hat_{ks} = c_{1,ks} / n_{ks}, then uploads additive
    score U_k = sum (x_i - x_bar_{ks})(y_i - p_hat_{ks}) and Fisher info I_k = sum p_hat(1-p_hat)(x_i - x_bar)^2.
    Notice: In binary stratified tables, this is the exact ML Rao Score counterpart to Mantel-Haenszel!
    """
    score_sum = 0.0
    info_sum = 0.0
    for x_mat, y_vec in zip(xs, ys):
        counts = _strata_counts_2x2(x_mat[:, j], y_vec, [x_mat[:, c] for c in cond_idx])
        n00, n01, n10, n11 = counts[:, 0, 0], counts[:, 0, 1], counts[:, 1, 0], counts[:, 1, 1]
        r1, r0 = n10 + n11, n00 + n01
        c1, c0 = n01 + n11, n00 + n10
        tot = r0 + r1
        valid = tot > 0
        if not np.any(valid):
            continue
        n11, r1, r0, c1, c0, tot = n11[valid], r1[valid], r0[valid], c1[valid], c0[valid], tot[valid]
        score_sum += float(np.sum(n11 - (r1 * c1 / tot)))
        info_sum += float(np.sum((r1 * r0 * c1 * c0) / (tot * tot * tot)))
    if info_sum <= 1e-12:
        return 1.0
    z = abs(score_sum) / np.sqrt(info_sum)
    return float(2.0 * norm.sf(z))


def fed_fisher_pval(xs: List[np.ndarray], ys: List[np.ndarray], j: int, cond_idx: Sequence[int]) -> float:
    """Federated Fisher p-value meta-analysis (2K degrees of freedom)."""
    pvals = []
    for x_mat, y_vec in zip(xs, ys):
        g2, dof = fast_g2_stat_df(x_mat[:, j], y_vec, [x_mat[:, k] for k in cond_idx])
        if dof > 0:
            pvals.append(max(float(1.0 - chi2.cdf(g2, dof)), 1e-300))
    if not pvals:
        return 1.0
    stat = -2.0 * sum(np.log(p) for p in pvals)
    return float(1.0 - chi2.cdf(stat, 2 * len(pvals)))


def fed_sumg2_pval(xs: List[np.ndarray], ys: List[np.ndarray], j: int, cond_idx: Sequence[int]) -> float:
    """Federated stratified G^2 sum (sum of active degrees of freedom across K clients)."""
    tot_g2, tot_dof = 0.0, 0
    for x_mat, y_vec in zip(xs, ys):
        g2, dof = fast_g2_stat_df(x_mat[:, j], y_vec, [x_mat[:, k] for k in cond_idx])
        tot_g2 += g2
        tot_dof += dof
    return float(1.0 - chi2.cdf(tot_g2, tot_dof)) if tot_dof > 0 else 1.0


def federated_quantile_binarize(
    xs_train: List[np.ndarray],
    x_test: np.ndarray | None = None,
    n_bins: int = 64,
    binary_cols: Sequence[int] = (),
) -> Tuple[List[np.ndarray], np.ndarray | None, np.ndarray]:
    """Privacy-preserving Federated Histogram Quantile Binarization (ZERO raw data pooling!).

    Each client reports only local min/max and a fixed-bin histogram per continuous column;
    the server sums histograms (SecAgg-compatible) to estimate the global median threshold.
    """
    d = xs_train[0].shape[1]
    thresholds = np.zeros(d, dtype=float)
    bin_set = set(binary_cols)
    for j in range(d):
        if j in bin_set:
            thresholds[j] = 0.5
            continue
        g_min = min(float(np.min(x[:, j])) for x in xs_train)
        g_max = max(float(np.max(x[:, j])) for x in xs_train)
        if g_max - g_min < 1e-12:
            thresholds[j] = g_min
            continue
        edges = np.linspace(g_min, g_max, n_bins + 1)
        hist_sum = np.zeros(n_bins, dtype=np.float64)
        for x in xs_train:
            h, _ = np.histogram(x[:, j], bins=edges)
            hist_sum += h
        cdf = np.cumsum(hist_sum) / max(float(hist_sum.sum()), 1.0)
        idx = int(np.searchsorted(cdf, 0.5))
        idx = min(idx, n_bins - 1)
        thresholds[j] = 0.5 * (edges[idx] + edges[idx + 1])

    xs_bin = [(x > thresholds).astype(float) for x in xs_train]
    x_test_bin = (x_test > thresholds).astype(float) if x_test is not None else None
    return xs_bin, x_test_bin, thresholds
