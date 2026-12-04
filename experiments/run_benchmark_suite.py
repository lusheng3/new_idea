"""V3 Clean-Room Benchmark Suite for `FedEB-MB` (Resolves Red-Team F1, F2, F3, F7, M1, M3, M4, M8).

Key methodological guarantees:
1) 100% Unified Markov Blanket objective: EVERY method executes Order-Independent `PC-stable` +
   Explicit Collider Spouse Recovery at the EXACT SAME universal nominal level `alpha = 0.05` (zero test-set tuning!).
2) Unbiased Randomized DGP (`sample_natural_dag_weights`): NO tailored "1 weak first parent per target".
   Edges independently draw weak or moderate-strong signed weights across parents, children, and spouses,
   WITH +/-15% cross-client true-effect amplitude heterogeneity!
3) Complete prior controls: No-Prior (`Q-FedCMH-MB`), Equal-Sparsity Random Prior, Real Auditable LLM Prior,
   and Oracle MB Prior — plus 1-df comparable federated baselines (`FedFE-Logit-MB`, `FedIVW-OR-MB`)
   and the TRUE stratified upper bound (`Centralized-StratCMH-MB`).
4) Rigorous target-level statistics: Target-aggregated two-sided Wilcoxon signed-rank test +
   1000-resample cluster bootstrap 95% CI + Holm-Bonferroni correction against FIXED comparators!
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ci_tests import passes_homogeneity_gate
from src.data_generator import (
    compute_mb,
    eval_set_f1,
    generate_natural_binary_client,
    parse_bif,
    sample_natural_dag_weights,
    topo_order,
)
from src.llm_prior import load_prior_vector
from src.methods import (
    centralized_pooled_mb,
    centralized_strat_cmh_mb,
    fed_fe_logit_mb,
    fed_ivw_or_mb,
    fedeb_mb,
    fedlcs_mb,
    fedpc_fisher_mb,
    fedpc_sumg2_mb,
    q_fedcmh_mb,
)

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def target_level_stats(diffs_by_target: np.ndarray, seed: int = 2026) -> Tuple[float, float, float, float, int, int, int]:
    """Target-level mean diff, two-sided Wilcoxon p-value, 1000-resample cluster bootstrap 95% CI, and W/L/T."""
    mean_d = float(np.mean(diffs_by_target))
    wins = int(np.sum(diffs_by_target > 1e-9))
    losses = int(np.sum(diffs_by_target < -1e-9))
    ties = len(diffs_by_target) - wins - losses

    nonzero = diffs_by_target[np.abs(diffs_by_target) > 1e-12]
    if len(nonzero) >= 1:
        try:
            _, p_wil = wilcoxon(nonzero, alternative="two-sided", method="auto")
            p_wil = float(p_wil)
        except Exception:
            p_wil = 1.0
    else:
        p_wil = 1.0

    rng = np.random.default_rng(seed)
    n_t = len(diffs_by_target)
    boot = [float(np.mean(rng.choice(diffs_by_target, size=n_t, replace=True))) for _ in range(1000)]
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return mean_d, p_wil, ci_lo, ci_hi, wins, losses, ties


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def evaluate_network_group(
    group_name: str,
    dags_and_priors: List[Tuple[str, Dict[str, List[str]], Dict[str, List[str]]]],
    sizes: List[int],
    seeds: List[int],
) -> Tuple[List[dict], Dict[str, dict]]:
    methods = [
        "FedLCS-MB",
        "FedPC-Fisher-MB",
        "FedPC-SumG2-MB",
        "FedFE-Logit-MB",
        "FedIVW-OR-MB",
        "Q-FedCMH-MB(noPrior)",
        "FedEB-MB(RandomPrior)",
        "FedEB-MB(LLMPrior)",
        "FedEB-MB(OraclePrior)",
        "Central-StratCMH-MB",
        "Central-Pooled-MB",
    ]
    rows: List[dict] = []
    # Store per-target mean MB-F1 across seeds for rigorous target-level statistical testing!
    per_target_means: Dict[str, List[float]] = {m: [] for m in methods}
    shifts = [0.20 * np.sin(i) for i in range(len(sizes))]
    total_targets = 0
    eb_w1_list, eb_rho_list = [], []
    rand_w1_list = []

    for net_name, parents, prior_map in dags_and_priors:
        order = topo_order(parents)
        all_nodes = sorted(parents)
        # ZERO silent target dropping: evaluate EVERY multi-parent node in the DAG!
        targets = [t for t in all_nodes if len(parents.get(t, [])) >= 2]
        total_targets += len(targets)

        # Pre-generate one unbiased global dataset per seed (independent of which target we evaluate!)
        seed_clients = {}
        for seed in seeds:
            ew = sample_natural_dag_weights(parents, seed, weak_prob=0.40)
            rng = np.random.default_rng(seed + 500)
            seed_clients[seed] = [
                generate_natural_binary_client(parents, order, ew, n, rng, s, amp_hetero=0.15)
                for n, s in zip(sizes, shifts)
            ]

        for target in targets:
            mb = compute_mb(target, parents)
            fns = [n for n in all_nodes if n != target]
            d = len(fns)
            p_llm = load_prior_vector(prior_map, target, fns)
            p_oracle = np.array([1.0 if fn in mb else 0.0 for fn in fns], dtype=float)
            n_flagged = int(np.sum(p_llm))

            t_scores: Dict[str, List[float]] = {m: [] for m in methods}
            for seed in seeds:
                cls = seed_clients[seed]
                xs = [np.column_stack([c[n] for n in fns]) for c in cls]
                ys = [c[target] for c in cls]

                # Equal-sparsity random prior control
                rng_p = np.random.default_rng(seed * 997 + hash(target) % 10000)
                p_rand = np.zeros(d, dtype=float)
                if n_flagged > 0:
                    p_rand[rng_p.choice(d, size=min(n_flagged, d), replace=False)] = 1.0

                mb_llm, diag_llm = fedeb_mb(xs, ys, p_llm, alpha=0.05)
                mb_rand, diag_rand = fedeb_mb(xs, ys, p_rand, alpha=0.05)
                mb_orc, _ = fedeb_mb(xs, ys, p_oracle, alpha=0.05)
                eb_w1_list.append(diag_llm["w1"])
                eb_rho_list.append(diag_llm["rho"])
                rand_w1_list.append(diag_rand["w1"])

                sels = {
                    "FedLCS-MB": fedlcs_mb(xs, ys, alpha=0.05),
                    "FedPC-Fisher-MB": fedpc_fisher_mb(xs, ys, alpha=0.05),
                    "FedPC-SumG2-MB": fedpc_sumg2_mb(xs, ys, alpha=0.05),
                    "FedFE-Logit-MB": fed_fe_logit_mb(xs, ys, alpha=0.05),
                    "FedIVW-OR-MB": fed_ivw_or_mb(xs, ys, alpha=0.05),
                    "Q-FedCMH-MB(noPrior)": q_fedcmh_mb(xs, ys, alpha=0.05),
                    "FedEB-MB(RandomPrior)": mb_rand,
                    "FedEB-MB(LLMPrior)": mb_llm,
                    "FedEB-MB(OraclePrior)": mb_orc,
                    "Central-StratCMH-MB": centralized_strat_cmh_mb(xs, ys, alpha=0.05),
                    "Central-Pooled-MB": centralized_pooled_mb(xs, ys, alpha=0.05),
                }
                for m, sel in sels.items():
                    mf1, mp, mr = eval_set_f1(sel, fns, mb)
                    t_scores[m].append(mf1)
                    rows.append({
                        "group": group_name,
                        "network": net_name,
                        "target": target,
                        "seed": seed,
                        "method": m,
                        "mb_f1": round(mf1, 5),
                        "mb_precision": round(mp, 5),
                        "mb_recall": round(mr, 5),
                        "n_selected": len(sel),
                    })

            for m in methods:
                per_target_means[m].append(float(np.mean(t_scores[m])))

    # Target-level summary with Holm-adjusted Wilcoxon p-values against FIXED comparator `FedEB-MB(LLMPrior)`
    ref_arr = np.asarray(per_target_means["FedEB-MB(LLMPrior)"])
    comp_methods = [m for m in methods if m != "FedEB-MB(LLMPrior)"]
    raw_stats = {}
    raw_ps = []
    for m in comp_methods:
        diff_arr = ref_arr - np.asarray(per_target_means[m])
        st = target_level_stats(diff_arr)
        raw_stats[m] = st
        raw_ps.append(st[1])
    adj_ps = holm_adjust(raw_ps)
    holm_map = dict(zip(comp_methods, adj_ps))

    print(f"\n=== [{group_name}] (N_targets={total_targets} x {len(seeds)} seeds | "
          f"EB mean w1(LLM)={np.mean(eb_w1_list):.2f}, w1(Rand)={np.mean(rand_w1_list):.2f}) ===", flush=True)
    summary_dict = {}
    for m in methods:
        arr = np.asarray(per_target_means[m])
        if m == "FedEB-MB(LLMPrior)":
            print(f"  {m:23s} | Target-Mean MB_F1={arr.mean():.4f}±{arr.std():.4f} [REFERENCE]", flush=True)
            summary_dict[m] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4)}
        else:
            md, pw, clo, chi, w, l, ti = raw_stats[m]
            ph = holm_map[m]
            print(f"  {m:23s} | Target-Mean MB_F1={arr.mean():.4f}±{arr.std():.4f} | "
                  f"FedEB-m={md:+.4f} 95%CI[{clo:+.4f},{chi:+.4f}] W/L/T={w}/{l}/{ti} p_wil={pw:.2e} (Holm={ph:.2e})", flush=True)
            summary_dict[m] = {
                "mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4),
                "diff_vs_fedeb": round(md, 4), "ci_lo": round(clo, 4), "ci_hi": round(chi, 4),
                "p_wilcoxon": pw, "p_holm": ph, "w_l_t": f"{w}/{l}/{ti}",
            }
    return rows, summary_dict


def run_microsilo_and_hetero_stress(dags_and_priors: List[Tuple[str, Dict[str, List[str]], Dict[str, List[str]]]]) -> List[dict]:
    """K = 5 -> 30 Micro-Silo Fragmentation + +/-20% True Amplitude Heterogeneity + Adversarial Local Confounder!"""
    print("\n" + "=" * 95)
    print("EXP 3: Micro-Silo Scaling K = 5 -> 30 (Fixed N=1800, +/-20% True Amp Hetero + Spurious Hallucination)")
    print("=" * 95, flush=True)
    methods = [
        "FedLCS-MB",
        "FedPC-Fisher-MB",
        "FedFE-Logit-MB",
        "FedIVW-OR-MB",
        "Q-FedCMH-MB(noPrior)",
        "FedEB-MB(LLMPrior)",
        "Central-StratCMH-MB",
        "Central-Pooled-MB",
    ]
    rows: List[dict] = []
    for k_clients in [5, 10, 20, 30]:
        base_n = 1800 // k_clients
        k_sizes = [max(40, int(base_n * (1.35 - 0.70 * i / max(k_clients - 1, 1)))) for i in range(k_clients)]
        shifts = [0.25 * np.sin(i) for i in range(k_clients)]
        sc = {m: [] for m in methods}
        lk = {m: [] for m in methods}
        true_mb_false_reject = []

        for net_name, parents, prior_map in dags_and_priors:
            order = topo_order(parents)
            all_nodes = sorted(parents)
            targets = [t for t in all_nodes if len(parents.get(t, [])) >= 2]
            for seed in [0, 1]:
                ew = sample_natural_dag_weights(parents, seed + k_clients, weak_prob=0.40)
                rng = np.random.default_rng(seed + k_clients * 31)
                base_cls = [
                    generate_natural_binary_client(parents, order, ew, n, rng, s, amp_hetero=0.20)
                    for n, s in zip(k_sizes, shifts)
                ]
                for target in targets:
                    mb = compute_mb(target, parents)
                    base_fns = [n for n in all_nodes if n != target]
                    fns = base_fns + ["SpuriousLocal"]
                    sp_idx = len(fns) - 1
                    p_noisy = np.zeros(len(fns), dtype=float)
                    p_noisy[:len(base_fns)] = load_prior_vector(prior_map, target, base_fns)
                    p_noisy[sp_idx] = 1.0  # Adversarial hallucination!

                    xs, ys = [], []
                    for cid, (c, n) in enumerate(zip(base_cls, k_sizes)):
                        y_v = c[target]
                        sp_v = rng.binomial(1, np.where(y_v == 1, 0.85, 0.15)).astype(float) if cid < max(1, k_clients // 5) else rng.binomial(1, 0.50, size=n).astype(float)
                        xs.append(np.column_stack([c[nm] for nm in base_fns] + [sp_v]))
                        ys.append(y_v)

                    # Audit true MB false rejection rate of homogeneity gate under +/-20% true amplitude hetero!
                    for j_idx, fn in enumerate(base_fns):
                        if fn in mb:
                            true_mb_false_reject.append(0.0 if passes_homogeneity_gate(xs, ys, j_idx, ()) else 1.0)

                    mb_eb, _ = fedeb_mb(xs, ys, p_noisy, alpha=0.05)
                    sels = {
                        "FedLCS-MB": fedlcs_mb(xs, ys, alpha=0.05),
                        "FedPC-Fisher-MB": fedpc_fisher_mb(xs, ys, alpha=0.05),
                        "FedFE-Logit-MB": fed_fe_logit_mb(xs, ys, alpha=0.05),
                        "FedIVW-OR-MB": fed_ivw_or_mb(xs, ys, alpha=0.05),
                        "Q-FedCMH-MB(noPrior)": q_fedcmh_mb(xs, ys, alpha=0.05),
                        "FedEB-MB(LLMPrior)": mb_eb,
                        "Central-StratCMH-MB": centralized_strat_cmh_mb(xs, ys, alpha=0.05),
                        "Central-Pooled-MB": centralized_pooled_mb(xs, ys, alpha=0.05),
                    }
                    for m, sel in sels.items():
                        mf1, _, _ = eval_set_f1(sel, fns, mb)
                        sc[m].append(mf1)
                        lk[m].append(1.0 if sp_idx in sel else 0.0)

        t_rej = float(np.mean(true_mb_false_reject))
        for m in methods:
            rows.append({
                "K": k_clients,
                "avg_client_n": 1800 // k_clients,
                "method": m,
                "mean_mb_f1": round(float(np.mean(sc[m])), 4),
                "spurious_leak_rate": round(float(np.mean(lk[m])), 4),
                "true_mb_gate_false_reject": round(t_rej, 4),
            })
        print(f"  K={k_clients:2d} (TrueMB-GateRej={t_rej:.2%}) | " +
              " | ".join(f"{m.split('-')[0]}={np.mean(sc[m]):.3f}(Lk={np.mean(lk[m]):.1%})" for m in methods), flush=True)
    return rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    priors = json.loads((DATA_DIR / "priors" / "v3_mb_priors_auditable.json").read_text(encoding="utf-8"))
    custom = json.loads((DATA_DIR / "networks" / "v3_domain_dags.json").read_text(encoding="utf-8"))

    sizes = [500, 400, 350, 300, 250]
    std_dags = [(net, parse_bif(DATA_DIR / "networks" / f"{net}.bif"), priors[net]) for net in ("child", "alarm", "insurance")]
    zero_leak_dags = [
        (dk, custom[dk]["parents"], priors[dk])
        for dk in ("sepsis_aki_18", "sme_credit_18", "smartgrid_fault_18")
    ]
    child_par = parse_bif(DATA_DIR / "networks" / "child.bif")

    all_rows: List[dict] = []
    summaries: Dict[str, dict] = {}

    # 1. Standard 3 Networks (ALL 45 multi-parent targets x 5 seeds)
    r1, s1 = evaluate_network_group("Standard-3-Networks(45T)", std_dags, sizes, [0, 1, 2, 3, 4])
    all_rows.extend(r1)
    summaries["Standard-3-Networks(45T)"] = s1

    # 2. Large Zero-Leakage Custom Domain Benchmark (ALL 35+ multi-parent targets across 3 domains x 5 seeds!)
    r2, s2 = evaluate_network_group("ZeroLeakage-3-Domains(35+T)", zero_leak_dags, sizes, [0, 1, 2, 3, 4])
    all_rows.extend(r2)
    summaries["ZeroLeakage-3-Domains(35+T)"] = s2

    # 3. Paired Memorization Diagnostic: CHILD Standard Names vs Deeply Obfuscated X01..X20 (8 seeds)
    r3a, s3a = evaluate_network_group("CHILD-Named(6T)", [("child", child_par, priors["child"])], sizes, list(range(8)))
    r3b, s3b = evaluate_network_group("CHILD-Obfuscated-X01..X20(6T)", [("child_obf", child_par, priors["obfuscated_child_v3"])], sizes, list(range(8)))
    all_rows.extend(r3a + r3b)
    summaries["CHILD-Named(6T)"] = s3a
    summaries["CHILD-Obfuscated-X01..X20(6T)"] = s3b

    # Save main benchmark CSV & statistical summary JSON
    out_main = RESULTS_DIR / "v3_main_and_blind_benchmarks.csv"
    with out_main.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    (RESULTS_DIR / "v3_target_level_stats.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    # 4. Micro-silo K=5..30 Scaling + Amplitude Heterogeneity Audit
    scale_rows = run_microsilo_and_hetero_stress(std_dags)
    out_scale = RESULTS_DIR / "v3_microsilo_scaling.csv"
    with out_scale.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(scale_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scale_rows)

    print(f"\nSaved ALL V3 Clean-Room benchmark outputs:\n  - {out_main}\n  - {out_scale}", flush=True)


if __name__ == "__main__":
    main()
