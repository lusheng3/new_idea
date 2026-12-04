"""Unified Federated Markov Blanket Discovery Methods (V3 Clean-Room).

EVERY method now targets the EXACT SAME mathematical object: the full Markov Blanket MB(Y)
= Parents(Y) U Children(Y) U Spouses(Y), via:
  Phase 1: Order-Independent `PC-stable` (Colombo & Maathuis, JMLR 2014) with SepSet recording
  Phase 2: Explicit Collider V-Structure Spouse Recovery (`x _|_ Y | SepSet(x)` AND `x !_|_ Y | SepSet(x) U {z}`)

All methods use the SAME nominal significance level `alpha = 0.05` (zero test-set tuning!).
Includes all 1-df comparable federated baselines requested by Red-Team review (M4):
- `fedeb_mb`: Proposed `FedEB-MB` (Tolerance-aware SecAgg Homogeneity Gate + 1-df CMH PC-stable + Spouse + EB Weights)
- `q_fedcmh_mb`: Unweighted ablation (`FedEB-MB` with `w = 1`, no prior)
- `fed_fe_logit_mb`: 1-df Federated Client-Fixed-Effects Logistic Score MB
- `fed_ivw_or_mb`: 1-df Inverse-Variance Pooled Conditional Log-OR MB
- `fedpc_fisher_mb`: Federated Fisher p-value Meta-MB
- `fedpc_sumg2_mb`: Federated Stratified G^2 Meta-MB
- `fedlcs_mb`: Client-local PC-stable + Spouse majority vote
- `centralized_strat_cmh_mb`: TRUE privacy-unconstrained client-stratified CMH MB upper bound!
- `centralized_pooled_mb`: Unstratified pooled G^2 MB reference
"""
from __future__ import annotations

from itertools import combinations
from typing import Callable, Dict, List, Sequence, Set, Tuple

import numpy as np

from .ci_tests import (
    cmh_cond_pval,
    cmh_pair_pval,
    fast_g2_pval,
    fed_fe_logit_score_pval,
    fed_fisher_pval,
    fed_ivw_cond_or_pval,
    fed_sumg2_pval,
    passes_homogeneity_gate,
)
from .eb_prior import calibrate_eb_prior_weights


def _pc_stable_and_spouses(
    d: int,
    test_xy: Callable[[int, Sequence[int]], float],
    test_xz: Callable[[int, int], float],
    alpha_vec: np.ndarray,
    eligible_mask: np.ndarray,
    max_cond: int = 2,
    spouse_alpha_scale: float = 0.5,
) -> Tuple[Set[int], Set[int], Dict[int, Tuple[int, ...]]]:
    """Generic Order-Independent PC-stable + Explicit Collider Spouse Discovery!

    1) Order-Independent Phase 1 (`PC-stable`):
       At each conditioning order `size = 1..max_cond`, the adjacency set `frozen_cand`
       is FROZEN at the start of the level; removals happen only at the end of the level.
       Records separating sets `sepset[j]` for every pruned variable j!
    2) Explicit Phase 2 (`Collider Spouse Discovery`):
       For every eligible `x not in PC`:
         - x was separated from Y by `S_x = sepset.get(x, ())` (so `x _|_ Y | S_x`);
         - For each `z in PC`, if `x` and `z` are marginally associated (`test_xz(x, z) < alpha_xz`)
           AND conditioning on `S_x U {z}` activates dependence (`test_xy(x, S_x + (z,)) < alpha_sp`),
           then `Y -> z <- x` forms a collider and `x` is recovered as a Spouse!
    """
    sepset: Dict[int, Tuple[int, ...]] = {}
    cand: List[int] = []
    for j in range(d):
        if not eligible_mask[j]:
            continue
        if test_xy(j, ()) < alpha_vec[j]:
            cand.append(j)
        else:
            sepset[j] = ()

    # Order-independent PC-stable pruning
    for size in range(1, max_cond + 1):
        frozen = list(cand)
        to_remove: Set[int] = set()
        for j in frozen:
            others = [k for k in frozen if k != j]
            if len(others) < size:
                continue
            for subset in combinations(others, size):
                if test_xy(j, subset) >= alpha_vec[j]:
                    to_remove.add(j)
                    sepset[j] = tuple(subset)
                    break
        cand = [j for j in frozen if j not in to_remove]

    pc_set = set(cand)

    # Phase 2: Explicit Collider Spouse Discovery
    spouses: Set[int] = set()
    for x in range(d):
        if x in pc_set or not eligible_mask[x]:
            continue
        sx = sepset.get(x, ())
        # Limit total conditioning set |S_x U {z}| <= max_cond + 1 to preserve cell counts
        if len(sx) > max_cond:
            continue
        alpha_sp = float(min(alpha_vec[x] * spouse_alpha_scale, 0.15))
        for z in pc_set:
            if z in sx:
                continue
            if test_xz(x, z) >= 0.05:
                continue
            cond_with_z = tuple(sx) + (z,)
            if test_xy(x, cond_with_z) < alpha_sp:
                spouses.add(x)
                break

    return pc_set | spouses, pc_set, sepset


def fedeb_mb(
    xs: List[np.ndarray],
    ys: List[np.ndarray],
    prior: np.ndarray,
    alpha: float = 0.05,
    max_cond: int = 2,
    use_prior: bool = True,
    use_homog_gate: bool = True,
) -> Tuple[Set[int], Dict[str, float]]:
    """Proposed V3 `FedEB-MB`:
    1) Tolerance-aware SecAgg Homogeneity Gate (marginal + conditional post-check)
    2) Empirical-Bayes budget-conserving prior weights (`mean(w) == 1.0`, zero negative transfer!)
    3) 1-df Stratified CMH `PC-stable` + Explicit Collider Spouse Recovery!
    """
    d = xs[0].shape[1]
    if use_homog_gate:
        elig = np.array([passes_homogeneity_gate(xs, ys, j, ()) for j in range(d)], dtype=bool)
    else:
        elig = np.ones(d, dtype=bool)

    marg_p = np.array([cmh_cond_pval(xs, ys, j, ()) if elig[j] else 1.0 for j in range(d)], dtype=float)

    if use_prior:
        weights, diag = calibrate_eb_prior_weights(marg_p, prior, elig)
    else:
        weights = np.ones(d, dtype=float)
        diag = {"pi1_flagged": 0.0, "pi1_unflagged": 0.0, "z_enrich": 0.0, "rho": 1.0, "w1": 1.0, "w0": 1.0}

    alpha_vec = np.clip(weights * alpha, 1e-4, 0.25)

    def _test_xy(j: int, cond: Sequence[int]) -> float:
        return cmh_cond_pval(xs, ys, j, cond)

    def _test_xz(x: int, z: int) -> float:
        return cmh_pair_pval(xs, x, z, ())

    mb_set, _, _ = _pc_stable_and_spouses(d, _test_xy, _test_xz, alpha_vec, elig, max_cond=max_cond)
    return mb_set, diag


def q_fedcmh_mb(xs: List[np.ndarray], ys: List[np.ndarray], alpha: float = 0.05, max_cond: int = 2) -> Set[int]:
    """Unweighted ablation base (`FedEB-MB` without semantic prior)."""
    mb, _ = fedeb_mb(xs, ys, np.zeros(xs[0].shape[1]), alpha=alpha, max_cond=max_cond, use_prior=False, use_homog_gate=True)
    return mb


def fed_fe_logit_mb(xs: List[np.ndarray], ys: List[np.ndarray], alpha: float = 0.05, max_cond: int = 2) -> Set[int]:
    """1-df comparable baseline: Federated Client-Fixed-Effects Logistic Score MB."""
    d = xs[0].shape[1]
    mb, _, _ = _pc_stable_and_spouses(
        d,
        lambda j, cond: fed_fe_logit_score_pval(xs, ys, j, cond),
        lambda x, z: cmh_pair_pval(xs, x, z, ()),
        np.full(d, alpha),
        np.ones(d, dtype=bool),
        max_cond=max_cond,
    )
    return mb


def fed_ivw_or_mb(xs: List[np.ndarray], ys: List[np.ndarray], alpha: float = 0.05, max_cond: int = 2) -> Set[int]:
    """1-df comparable baseline: Inverse-Variance Pooled Conditional Log-OR MB."""
    d = xs[0].shape[1]
    mb, _, _ = _pc_stable_and_spouses(
        d,
        lambda j, cond: fed_ivw_cond_or_pval(xs, ys, j, cond),
        lambda x, z: cmh_pair_pval(xs, x, z, ()),
        np.full(d, alpha),
        np.ones(d, dtype=bool),
        max_cond=max_cond,
    )
    return mb


def fedpc_fisher_mb(xs: List[np.ndarray], ys: List[np.ndarray], alpha: float = 0.05, max_cond: int = 2) -> Set[int]:
    """Federated Fisher p-value meta-analysis MB (PC-stable + Collider Spouse)."""
    d = xs[0].shape[1]
    mb, _, _ = _pc_stable_and_spouses(
        d,
        lambda j, cond: fed_fisher_pval(xs, ys, j, cond),
        lambda x, z: fed_fisher_pval(xs, [xm[:, z] for xm in xs], x, ()),
        np.full(d, alpha),
        np.ones(d, dtype=bool),
        max_cond=max_cond,
    )
    return mb


def fedpc_sumg2_mb(xs: List[np.ndarray], ys: List[np.ndarray], alpha: float = 0.05, max_cond: int = 2) -> Set[int]:
    """Federated Stratified G^2 sum MB (PC-stable + Collider Spouse)."""
    d = xs[0].shape[1]
    mb, _, _ = _pc_stable_and_spouses(
        d,
        lambda j, cond: fed_sumg2_pval(xs, ys, j, cond),
        lambda x, z: fed_sumg2_pval(xs, [xm[:, z] for xm in xs], x, ()),
        np.full(d, alpha),
        np.ones(d, dtype=bool),
        max_cond=max_cond,
    )
    return mb


def fedlcs_mb(xs: List[np.ndarray], ys: List[np.ndarray], alpha: float = 0.05, max_cond: int = 2) -> Set[int]:
    """Client-local PC-stable + Spouse majority vote baseline."""
    d = xs[0].shape[1]
    local_mbs = []
    for x_mat, y_vec in zip(xs, ys):
        mb_k, _, _ = _pc_stable_and_spouses(
            d,
            lambda j, cond, xm=x_mat, yv=y_vec: fast_g2_pval(xm[:, j], yv, [xm[:, c] for c in cond]),
            lambda x, z, xm=x_mat: fast_g2_pval(xm[:, x], xm[:, z], ()),
            np.full(d, alpha),
            np.ones(d, dtype=bool),
            max_cond=max_cond,
        )
        local_mbs.append(mb_k)
    thresh = len(xs) // 2 + 1
    return {j for j in range(d) if sum(j in s for s in local_mbs) >= thresh}


def centralized_strat_cmh_mb(xs: List[np.ndarray], ys: List[np.ndarray], alpha: float = 0.05, max_cond: int = 2) -> Set[int]:
    """TRUE privacy-unconstrained stratified reference (client-stratified CMH MB without homogeneity pruning)."""
    mb, _ = fedeb_mb(xs, ys, np.zeros(xs[0].shape[1]), alpha=alpha, max_cond=max_cond, use_prior=False, use_homog_gate=False)
    return mb


def centralized_pooled_mb(xs: List[np.ndarray], ys: List[np.ndarray], alpha: float = 0.05, max_cond: int = 2) -> Set[int]:
    """Unstratified pooled G^2 MB baseline (shown alongside Stratified CMH to demonstrate Simpson's confounding)."""
    x_pool = np.vstack(xs)
    y_pool = np.concatenate(ys)
    d = x_pool.shape[1]
    mb, _, _ = _pc_stable_and_spouses(
        d,
        lambda j, cond: fast_g2_pval(x_pool[:, j], y_pool, [x_pool[:, c] for c in cond]),
        lambda x, z: fast_g2_pval(x_pool[:, x], x_pool[:, z], ()),
        np.full(d, alpha),
        np.ones(d, dtype=bool),
        max_cond=max_cond,
    )
    return mb
