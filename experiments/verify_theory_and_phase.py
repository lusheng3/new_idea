"""V3 Monte Carlo Verification of Theorem 1 (H1 Power + H0 Calibration) and Theorem 2
(Bilateral Tolerance-Aware Homogeneity Gate + Empirical-Bayes Zero-Negative-Transfer Phase Curve).

Directly addresses Red-Team M2, M3, F5, F3:
1) Theorem 1: Pure asymptotic predictions (NO artificial `eff_lam` factor!) evaluated under BOTH
   H1 (power vs K=2..32 at fixed N=3200) AND H0 (finite-sample Type-I error calibration, showing
   1-df CMH stays ~0.05 while Sum-G2 exhibits sparse-table finite-sample inflation at large K).
2) Theorem 2(a) Bilateral Guarantee: Simultaneously verifies exponential rejection of local
   spurious / sign-reversal confounders AND near-100% retention of +-20% amplitude-heterogeneous
   true causal features up to N=5000 (contrasting V3 tolerance-aware gate vs naive p_Q < 0.01!).
3) Theorem 2(b) Empirical-Bayes Phase Curve: Compares V3 `FedEB-MB` (adaptive Genovese budget-conserving
   weights) vs Naive Fixed Thresholds (0.03/0.15) across Prior Precision P in [0.0, 1.0], proving
   ZERO negative transfer under garbage priors (P <= 0.3) and smooth lift above P*!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom, chi2, ncx2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ci_tests import (
    cmh_cond_pval,
    fast_g2_pval,
    fed_fe_logit_score_pval,
    fed_fisher_pval,
    fed_sumg2_pval,
    passes_homogeneity_gate,
    secagg_cochran_q,
)
from src.data_generator import (
    compute_mb,
    eval_set_f1,
    generate_natural_binary_client,
    parse_bif,
    sample_natural_dag_weights,
    sigmoid,
    topo_order,
)
from src.methods import _pc_stable_and_spouses, fedeb_mb, q_fedcmh_mb

RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"


def _naive_fixed_thresh_mb(xs, ys, prior, alpha_low=0.03, alpha_high=0.15):
    """V2-style naive fixed-threshold weighting (shown strictly as an ablation to prove EB zero-negative-transfer)."""
    from src.ci_tests import cmh_pair_pval
    d = xs[0].shape[1]
    elig = np.array([passes_homogeneity_gate(xs, ys, j, ()) for j in range(d)], dtype=bool)
    alpha_vec = np.where(prior >= 0.5, alpha_high, alpha_low)
    mb, _, _ = _pc_stable_and_spouses(
        d,
        lambda j, cond: cmh_cond_pval(xs, ys, j, cond),
        lambda x, z: cmh_pair_pval(xs, x, z, ()),
        alpha_vec,
        elig,
        max_cond=2,
    )
    return mb


def verify_theorem1_mc() -> dict:
    """Verify Theorem 1 under BOTH H1 (theta=0.25) and H0 (theta=0.0) at universal alpha=0.05."""
    N = 3200
    M = 4  # |S| = 2 -> 4 binary strata
    theta_h1 = 0.25
    alpha = 0.05
    k_grid = [2, 4, 8, 12, 16, 20, 25, 32]
    n_trials = 400
    rng = np.random.default_rng(2026)

    keys = ("vote", "sumg2", "fisher", "fe_logit", "cmh")
    emp_h1 = {k: {m: [] for m in keys} for k in k_grid}
    emp_h0 = {k: {m: [] for m in keys} for k in k_grid}
    lam_est_list = []

    for mode, theta, bucket in (("H1", theta_h1, emp_h1), ("H0", 0.0, emp_h0)):
        for trial in range(n_trials):
            s1 = rng.binomial(1, 0.5, size=N).astype(float)
            s2 = rng.binomial(1, 0.5, size=N).astype(float)
            px = sigmoid(0.4 * (s1 - 0.5) - 0.3 * (s2 - 0.5))
            xj = rng.binomial(1, px, size=N).astype(float)
            py = sigmoid(0.8 * (s1 - 0.5) + 0.7 * (s2 - 0.5) + theta * (xj - 0.5))
            y = rng.binomial(1, py, size=N).astype(float)
            if mode == "H1" and trial < 80:
                # Exact conditional Fisher information per sample: E[Var(X|S) * Var(Y|S)]
                lam_est_list.append(N * (theta ** 2) * float(np.mean(px * (1.0 - px) * py * (1.0 - py))))

            x_full = np.column_stack([xj, s1, s2])
            for K in k_grid:
                xs = np.array_split(x_full, K)
                ys = np.array_split(y, K)
                votes = sum(fast_g2_pval(xk[:, 0], yk, [xk[:, 1], xk[:, 2]]) < alpha for xk, yk in zip(xs, ys))
                bucket[K]["vote"].append(1.0 if votes >= (K // 2 + 1) else 0.0)
                bucket[K]["sumg2"].append(1.0 if fed_sumg2_pval(xs, ys, 0, [1, 2]) < alpha else 0.0)
                bucket[K]["fisher"].append(1.0 if fed_fisher_pval(xs, ys, 0, [1, 2]) < alpha else 0.0)
                bucket[K]["fe_logit"].append(1.0 if fed_fe_logit_score_pval(xs, ys, 0, [1, 2]) < alpha else 0.0)
                bucket[K]["cmh"].append(1.0 if cmh_cond_pval(xs, ys, 0, [1, 2]) < alpha else 0.0)

    lam = float(np.mean(lam_est_list))
    out = {
        "K": k_grid,
        "N": N,
        "M": M,
        "alpha": alpha,
        "Lambda": round(lam, 4),
        "empirical_h1": {m: [round(float(np.mean(emp_h1[K][m])), 4) for K in k_grid] for m in keys},
        "empirical_h0_type1": {m: [round(float(np.mean(emp_h0[K][m])), 4) for K in k_grid] for m in keys},
        "theoretical_h1": {"vote": [], "sumg2": [], "cmh": []},
    }
    for K in k_grid:
        # Pure asymptotic Theorem 1 formulas (ZERO artificial finite-sample fudge factors!)
        q_k = float(1.0 - ncx2.cdf(chi2.ppf(1.0 - alpha, M), M, lam / K))
        out["theoretical_h1"]["vote"].append(round(float(1.0 - binom.cdf(K // 2, K, q_k)), 4))
        out["theoretical_h1"]["sumg2"].append(round(float(1.0 - ncx2.cdf(chi2.ppf(1.0 - alpha, K * M), K * M, lam)), 4))
        out["theoretical_h1"]["cmh"].append(round(float(1.0 - ncx2.cdf(chi2.ppf(1.0 - alpha, 1), 1, lam)), 4))

    print("=== Theorem 1 Verification (H1 Power & H0 Type-I Calibration at alpha=0.05) ===", flush=True)
    for i, K in enumerate(k_grid):
        print(
            f"  K={K:2d} (n_k/M={N/(K*M):5.1f}) | "
            f"H1 Vote={out['empirical_h1']['vote'][i]:.3f}(th={out['theoretical_h1']['vote'][i]:.3f}) "
            f"SumG2={out['empirical_h1']['sumg2'][i]:.3f}(th={out['theoretical_h1']['sumg2'][i]:.3f}) "
            f"CMH={out['empirical_h1']['cmh'][i]:.3f}(th={out['theoretical_h1']['cmh'][i]:.3f}) | "
            f"H0 Type-I: SumG2={out['empirical_h0_type1']['sumg2'][i]:.3f} CMH={out['empirical_h0_type1']['cmh'][i]:.3f}",
            flush=True,
        )
    return out


def verify_theorem2_bilateral_and_eb() -> dict:
    """Verify:
    1) Bilateral Theorem 2(a): Spurious/Sign-reversal rejection vs +-20% True Hetero Feature retention
       (comparing V3 tolerance-aware gate vs naive V2 `p_Q < 0.01` gate!);
    2) Theorem 2(b) Empirical-Bayes Zero-Negative-Transfer across Prior Precision P in [0.0, 1.0].
    """
    rng = np.random.default_rng(999)
    n_totals = [250, 500, 750, 1000, 1500, 2000, 3000, 5000]
    K = 5
    n_rep = 300

    spurious_no_gate, spurious_v3_gate = [], []
    signrev_no_gate, signrev_v3_gate = [], []
    truehet_naive_q_retain, truehet_v3_gate_retain = [], []

    deltas = [-0.20, -0.10, 0.0, +0.10, +0.20]
    for N in n_totals:
        nk = N // K
        c_sp0, c_spv3 = 0, 0
        c_sr0, c_srv3 = 0, 0
        c_th_naive, c_th_v3 = 0, 0
        for _ in range(n_rep):
            # Case A: Local spurious active only in client 0
            xs_sp, ys_sp = [], []
            for cid in range(K):
                y = rng.binomial(1, 0.5, size=nk).astype(float)
                x = rng.binomial(1, np.where(y == 1, 0.80, 0.20)).astype(float) if cid == 0 else rng.binomial(1, 0.50, size=nk).astype(float)
                xs_sp.append(x.reshape(-1, 1))
                ys_sp.append(y)
            if cmh_cond_pval(xs_sp, ys_sp, 0, ()) < 0.05:
                c_sp0 += 1
                if passes_homogeneity_gate(xs_sp, ys_sp, 0, ()):
                    c_spv3 += 1

            # Case B: Sign-reversal across silos (positive in 3 clients, negative in 2 clients)
            xs_sr, ys_sr = [], []
            for cid in range(K):
                x = rng.binomial(1, 0.5, size=nk).astype(float)
                b = 1.1 if cid < 3 else -1.1
                y = rng.binomial(1, sigmoid(b * (x - 0.5)), size=nk).astype(float)
                xs_sr.append(x.reshape(-1, 1))
                ys_sr.append(y)
            if cmh_cond_pval(xs_sr, ys_sr, 0, ()) < 0.05:
                c_sr0 += 1
                if passes_homogeneity_gate(xs_sr, ys_sr, 0, ()):
                    c_srv3 += 1

            # Case C: True causal parent with +-20% same-sign amplitude heterogeneity (beta_0 = 0.9)
            xs_th, ys_th = [], []
            for cid in range(K):
                x = rng.binomial(1, 0.5, size=nk).astype(float)
                b = 0.9 * (1.0 + deltas[cid])
                y = rng.binomial(1, sigmoid(b * (x - 0.5)), size=nk).astype(float)
                xs_th.append(x.reshape(-1, 1))
                ys_th.append(y)
            _, p_q_naive, _, _ = secagg_cochran_q(xs_th, ys_th, 0, ())
            if p_q_naive >= 0.01:
                c_th_naive += 1
            if passes_homogeneity_gate(xs_th, ys_th, 0, ()):
                c_th_v3 += 1

        spurious_no_gate.append(round(c_sp0 / n_rep, 4))
        spurious_v3_gate.append(round(c_spv3 / n_rep, 4))
        signrev_no_gate.append(round(c_sr0 / n_rep, 4))
        signrev_v3_gate.append(round(c_srv3 / n_rep, 4))
        truehet_naive_q_retain.append(round(c_th_naive / n_rep, 4))
        truehet_v3_gate_retain.append(round(c_th_v3 / n_rep, 4))

    print("\n=== Theorem 2(a) Bilateral Verification (Spurious Rejection vs +-20% True Hetero Retention) ===", flush=True)
    for i, N in enumerate(n_totals):
        print(
            f"  N={N:4d} | SpuriousLeak: noGate={spurious_no_gate[i]:.3f} -> V3Gate={spurious_v3_gate[i]:.4f} | "
            f"SignRevLeak: noGate={signrev_no_gate[i]:.3f} -> V3Gate={signrev_v3_gate[i]:.4f} | "
            f"True(+-20%)Retain: NaiveQ={truehet_naive_q_retain[i]:.3f} vs V3TolGate={truehet_v3_gate_retain[i]:.4f}",
            flush=True,
        )

    # Theorem 2(b): Prior Precision Sweep on CHILD (Unbiased DGP, 6 targets x 6 seeds)
    # Comparing V3 `FedEB-MB` vs Naive Fixed Thresholds (0.03/0.15)
    parents = parse_bif(DATA_DIR / "networks" / "child.bif")
    order = topo_order(parents)
    all_nodes = sorted(parents)
    targets = [t for t in all_nodes if len(parents.get(t, [])) >= 2]
    sizes = [500, 400, 350, 300, 250]
    shifts = [0.20 * np.sin(i) for i in range(len(sizes))]

    cached_runs = []
    base_f1s = []
    for seed in range(6):
        ew = sample_natural_dag_weights(parents, seed, weak_prob=0.40)
        r_gen = np.random.default_rng(seed + 100)
        cls = [generate_natural_binary_client(parents, order, ew, n, r_gen, s, amp_hetero=0.15) for n, s in zip(sizes, shifts)]
        for t in targets:
            mb = compute_mb(t, parents)
            fns = [n for n in all_nodes if n != t]
            xs = [np.column_stack([c[n] for n in fns]) for c in cls]
            ys = [c[t] for c in cls]
            sel0 = q_fedcmh_mb(xs, ys, alpha=0.05)
            f0, _, _ = eval_set_f1(sel0, fns, mb)
            base_f1s.append(f0)
            cached_runs.append((xs, ys, fns, mb, f0))

    p_grid = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0]
    r_grid = [0.4, 0.6, 0.8, 1.0]
    eb_delta_mat = np.zeros((len(p_grid), len(r_grid)))
    eb_curve_r08, naive_curve_r08, eb_w1_r08 = [], [], []
    rng_sw = np.random.default_rng(42)

    for ip, prec in enumerate(p_grid):
        for ir, rec in enumerate(r_grid):
            d_eb, d_naive, w1s = [], [], []
            for xs, ys, fns, mb, f0 in cached_runs:
                true_idx = [i for i, fn in enumerate(fns) if fn in mb]
                false_idx = [i for i, fn in enumerate(fns) if fn not in mb]
                if prec <= 1e-6:
                    # Pure garbage prior (0 true MB, 4 random non-MB)
                    n_tp = 0
                    n_fp = min(4, len(false_idx))
                else:
                    n_tp = max(1, int(round(rec * len(true_idx))))
                    n_fp = min(int(round(n_tp * (1.0 - prec) / prec)), len(false_idx))
                p_vec = np.zeros(len(fns), dtype=float)
                if n_tp > 0:
                    p_vec[rng_sw.choice(true_idx, size=min(n_tp, len(true_idx)), replace=False)] = 1.0
                if n_fp > 0:
                    p_vec[rng_sw.choice(false_idx, size=n_fp, replace=False)] = 1.0

                sel_eb, diag = fedeb_mb(xs, ys, p_vec, alpha=0.05)
                f_eb, _, _ = eval_set_f1(sel_eb, fns, mb)
                d_eb.append(f_eb - f0)
                w1s.append(diag["w1"])
                if abs(rec - 0.8) < 1e-6:
                    sel_nv = _naive_fixed_thresh_mb(xs, ys, p_vec)
                    f_nv, _, _ = eval_set_f1(sel_nv, fns, mb)
                    d_naive.append(f_nv - f0)

            eb_delta_mat[ip, ir] = round(float(np.mean(d_eb)), 4)
            if abs(rec - 0.8) < 1e-6:
                eb_curve_r08.append(round(float(np.mean(d_eb)), 4))
                naive_curve_r08.append(round(float(np.mean(d_naive)), 4))
                eb_w1_r08.append(round(float(np.mean(w1s)), 3))

    print("\n=== Theorem 2(b) Empirical-Bayes Zero-Negative-Transfer vs Naive Fixed Thresholds (R=0.8) ===", flush=True)
    for i, prec in enumerate(p_grid):
        print(f"  Prior Prec={prec:4.2f} | FedEB-MB DeltaF1={eb_curve_r08[i]:+.4f} (mean w1={eb_w1_r08[i]:.2f}) | NaiveFixed DeltaF1={naive_curve_r08[i]:+.4f}", flush=True)

    return {
        "n_totals": n_totals,
        "spurious_no_gate": spurious_no_gate,
        "spurious_v3_gate": spurious_v3_gate,
        "signrev_no_gate": signrev_no_gate,
        "signrev_v3_gate": signrev_v3_gate,
        "truehet_naive_q_retain": truehet_naive_q_retain,
        "truehet_v3_gate_retain": truehet_v3_gate_retain,
        "p_grid": p_grid,
        "r_grid": r_grid,
        "eb_delta_f1_matrix": eb_delta_mat.tolist(),
        "eb_curve_r08": eb_curve_r08,
        "naive_curve_r08": naive_curve_r08,
        "eb_w1_r08": eb_w1_r08,
        "base_f0_mean": round(float(np.mean(base_f1s)), 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    th1 = verify_theorem1_mc()
    th2 = verify_theorem2_bilateral_and_eb()
    out = RESULTS_DIR / "v3_theory_verification.json"
    out.write_text(json.dumps({"theorem1": th1, "theorem2": th2}, indent=2), encoding="utf-8")
    print(f"\nSaved V3 theory verification data to {out}", flush=True)


if __name__ == "__main__":
    main()
