"""V3 Fair & Full-Strength Head-to-Head vs KDD 2026 Official `DC-FNCD` (Resolves Red-Team F4!).

Fairness guarantees directly addressing Red-Team audit:
1) Continuous Latent Nonlinear SEM (`generate_continuous_sem_client`):
   - `DC-FNCD (KDD'26)` receives NATIVE CONTINUOUS observations (full nonlinear CF-CI + ANM power!).
   - Discrete federated MB methods (`FedLCS-MB`, `FedPC-Fisher-MB`, `FedFE-Logit-MB`, `Q-FedCMH-MB`, `FedEB-MB`)
     receive ONLY federated-quantile binarized data (`federated_quantile_binarize`, zero raw pooling!).
2) `DC-FNCD` is invoked with its OFFICIAL DEFAULT parameters:
   `alpha=0.01`, `max_k=3`, `n_permutations=200` (which sets `n_frequencies=200` internally in `dc_fncd_speed.py`!).
3) Evaluates across 3 distinct domains (`CHILD`, `SepsisAKI-18`, `SmartGridFault-18`) — ALL 33 multi-parent targets,
   parallelizing the 6 independent `(graph, seed)` runs across CPU cores, saving `results/sota_dcfncd_comparison.csv`!
"""
from __future__ import annotations

import concurrent.futures
import csv
import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
sys.modules["torch"] = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DC_FNCD_ROOT = Path(r"E:\因果研究\repro\DC-FNCD-official")
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(DC_FNCD_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

METHODS = [
    "DC-FNCD(KDD26,Cont,Default)",
    "FedLCS-MB",
    "FedPC-Fisher-MB",
    "FedFE-Logit-MB",
    "Q-FedCMH-MB(noPrior)",
    "FedEB-MB(LLMPrior)",
    "Central-StratCMH-MB",
]


def extract_dcfncd_mb(res: dict, target_idx: int, all_nodes: List[str]) -> Set[str]:
    skel = np.asarray(res["skeleton"])
    n_tot = len(all_nodes)
    pc_idx = {j for j in range(n_tot) if j != target_idx and (skel[target_idx, j] != 0 or skel[j, target_idx] != 0)}
    dir_edges = set(res.get("cpdag", {}).get("directed_edges", []))
    children_idx = {int(v) for u, v in dir_edges if int(u) == target_idx}
    spouses_idx = {int(u) for u, v in dir_edges if int(v) in children_idx and int(u) != target_idx}
    return {all_nodes[j] for j in (pc_idx | spouses_idx)}


def run_one_graph_seed(args: Tuple[str, Dict[str, List[str]], Dict[str, List[str]], int]) -> Tuple[str, int, float, List[dict]]:
    warnings.filterwarnings("ignore")
    sys.modules["torch"] = None  # type: ignore
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(DC_FNCD_ROOT))

    from Code_DC_FNCD.dc_fncd_speed import dc_fncd
    from src.ci_tests import federated_quantile_binarize
    from src.data_generator import (
        compute_mb,
        eval_set_f1,
        generate_continuous_sem_client,
        sample_natural_dag_weights,
        topo_order,
    )
    from src.llm_prior import load_prior_vector
    from src.methods import (
        centralized_strat_cmh_mb,
        fed_fe_logit_mb,
        fedeb_mb,
        fedlcs_mb,
        fedpc_fisher_mb,
        q_fedcmh_mb,
    )

    gname, gpar, gpmap, seed = args
    sizes = [450, 350, 300, 250, 200]
    shifts = [0.0, 0.25, -0.25, 0.15, -0.15]
    ord_g = topo_order(gpar)
    nodes_g = sorted(gpar)
    targets = [t for t in nodes_g if len(gpar.get(t, [])) >= 2]

    ew = sample_natural_dag_weights(gpar, seed + 444, weak_prob=0.40)
    rng = np.random.default_rng(seed + 888)
    cls_cont = [generate_continuous_sem_client(gpar, ord_g, ew, n, rng, s, amp_hetero=0.10) for n, s in zip(sizes, shifts)]
    full_cont = [np.column_stack([c[n] for n in nodes_g]) for c in cls_cont]

    # 1. FULL-STRENGTH Official KDD 2026 DC-FNCD on NATIVE CONTINUOUS data!
    t0 = time.perf_counter()
    res_dcf = dc_fncd(
        full_cont,
        alpha=0.01,
        max_k=3,
        n_permutations=200,  # Official default -> sets n_frequencies=200!
        backend="numpy",
        random_state=seed,
        n_jobs=1,
        verbose=False,
    )
    dcf_sec = time.perf_counter() - t0

    # 2. Privacy-preserving Federated Quantile Binarization for discrete methods (zero raw pooling!)
    full_bin, _, _ = federated_quantile_binarize(full_cont)

    out_rows: List[dict] = []
    for t in targets:
        t_idx = nodes_g.index(t)
        mb = compute_mb(t, gpar)
        fns = [n for n in nodes_g if n != t]
        feat_idx = [i for i in range(len(nodes_g)) if i != t_idx]
        p_vec = load_prior_vector(gpmap, t, fns)

        xs_b = [fb[:, feat_idx] for fb in full_bin]
        ys_b = [fb[:, t_idx] for fb in full_bin]

        dcf_names = extract_dcfncd_mb(res_dcf, t_idx, nodes_g)
        dcf_idx = {fns.index(nm) for nm in dcf_names if nm in fns}

        t1 = time.perf_counter()
        mb_eb, _ = fedeb_mb(xs_b, ys_b, p_vec, alpha=0.05)
        eb_sec = time.perf_counter() - t1

        sels = {
            "DC-FNCD(KDD26,Cont,Default)": dcf_idx,
            "FedLCS-MB": fedlcs_mb(xs_b, ys_b, alpha=0.05),
            "FedPC-Fisher-MB": fedpc_fisher_mb(xs_b, ys_b, alpha=0.05),
            "FedFE-Logit-MB": fed_fe_logit_mb(xs_b, ys_b, alpha=0.05),
            "Q-FedCMH-MB(noPrior)": q_fedcmh_mb(xs_b, ys_b, alpha=0.05),
            "FedEB-MB(LLMPrior)": mb_eb,
            "Central-StratCMH-MB": centralized_strat_cmh_mb(xs_b, ys_b, alpha=0.05),
        }
        for m, s in sels.items():
            mf1, mp, mr = eval_set_f1(s, fns, mb)
            out_rows.append({
                "network": gname,
                "target": t,
                "seed": seed,
                "method": m,
                "mb_f1": round(mf1, 5),
                "mb_precision": round(mp, 5),
                "mb_recall": round(mr, 5),
                "dcfncd_fullgraph_sec": round(dcf_sec, 2),
                "fedeb_target_sec": round(eb_sec, 4),
            })

    del res_dcf, full_cont, full_bin
    gc.collect()
    return gname, seed, dcf_sec, out_rows


def main() -> None:
    from src.data_generator import parse_bif

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    priors = json.loads((DATA_DIR / "priors" / "v3_mb_priors_auditable.json").read_text(encoding="utf-8"))
    custom = json.loads((DATA_DIR / "networks" / "v3_domain_dags.json").read_text(encoding="utf-8"))
    child_par = parse_bif(DATA_DIR / "networks" / "child.bif")

    dags = [
        ("CHILD", child_par, priors["child"]),
        ("SepsisAKI-18", custom["sepsis_aki_18"]["parents"], priors["sepsis_aki_18"]),
        ("SmartGridFault-18", custom["smartgrid_fault_18"]["parents"], priors["smartgrid_fault_18"]),
    ]

    jobs = [(gname, gpar, gpmap, seed) for gname, gpar, gpmap in dags for seed in (0, 1)]
    print(f"Launching {len(jobs)} parallel full-strength DC-FNCD(n_perm=200, max_k=3, alpha=0.01) jobs across 6 cores...", flush=True)

    rows: List[dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run_one_graph_seed, j): (j[0], j[3]) for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            gname, seed, dcf_sec, r_list = fut.result()
            rows.extend(r_list)
            dcf_m = np.mean([r["mb_f1"] for r in r_list if r["method"] == "DC-FNCD(KDD26,Cont,Default)"])
            eb_m = np.mean([r["mb_f1"] for r in r_list if r["method"] == "FedEB-MB(LLMPrior)"])
            q_m = np.mean([r["mb_f1"] for r in r_list if r["method"] == "Q-FedCMH-MB(noPrior)"])
            print(f"  [DONE] {gname:18s} seed={seed} | dcfncd_time={dcf_sec:6.1f}s | DC-FNCD={dcf_m:.3f} | Q-FedCMH={q_m:.3f} | FedEB-MB={eb_m:.3f}", flush=True)

    rows.sort(key=lambda r: (r["network"], r["target"], r["seed"], METHODS.index(r["method"])))
    out_csv = RESULTS_DIR / "sota_dcfncd_comparison.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Per-Domain Summary (Continuous Nonlinear SEM, Official Full DC-FNCD) ===", flush=True)
    for gname, _, _ in dags:
        sub = [r for r in rows if r["network"] == gname]
        print(
            f"  [{gname:18s}] | " +
            " | ".join(f"{m.split('(')[0]}={np.mean([r['mb_f1'] for r in sub if r['method']==m]):.3f}" for m in METHODS),
            flush=True,
        )

    all_targets = sorted({(r["network"], r["target"]) for r in rows})
    by_m = {
        m: np.array([np.mean([r["mb_f1"] for r in rows if (r["network"], r["target"]) == tk and r["method"] == m]) for tk in all_targets])
        for m in METHODS
    }
    ref = by_m["FedEB-MB(LLMPrior)"]
    print(f"\n=== Target-Level Summary Across ALL {len(all_targets)} Targets (Continuous Nonlinear SEM) ===", flush=True)
    for m in METHODS:
        arr = by_m[m]
        if m == "FedEB-MB(LLMPrior)":
            print(f"  {m:28s} | MB_F1={arr.mean():.4f}±{arr.std():.4f} [REFERENCE]", flush=True)
        else:
            diff = ref - arr
            nz = diff[np.abs(diff) > 1e-12]
            pw = float(wilcoxon(nz)[1]) if len(nz) > 0 else 1.0
            print(f"  {m:28s} | MB_F1={arr.mean():.4f}±{arr.std():.4f} | FedEB-m={diff.mean():+.4f} (Target Wilcoxon p={pw:.3e})", flush=True)
    print(f"Saved verifiable CSV to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
