"""100% Real Features (Real X) + 100% Real Labels (Real Y) Multi-Center Non-IID & OOD Benchmark.

Evaluates `FedQ-Prior (Ours-V2)` against pure statistical and sparse-learning baselines on:
- Clinical Diabetes Progression (`N=442`)
- Breast Cancer Cytology (`N=569`)
- Wine Biochemical Assay (`N=178`, ultra-small client silos `n_k ~ 28`)
"""
from __future__ import annotations

import csv
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
from scipy.stats import ttest_rel
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_prior import load_prior_vector
from src.methods import (
    fedlcs_majority,
    fedpc_fisher,
    fedpc_sumg2,
    fedq_prior,
    q_fedcmh_no_prior,
)

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def jaccard_stability(sets: List[Set[int]]) -> float:
    pairs = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in combinations(sets, 2)]
    return float(np.mean(pairs)) if pairs else 1.0


def split_noniid_ood(
    x_cont: np.ndarray,
    y_real: np.ndarray,
    split_col: int,
    k_clients: int,
    rng: np.random.Generator,
    add_site_proxies: bool,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    order = np.argsort(x_cont[:, split_col] + rng.normal(0, 0.15 * np.std(x_cont[:, split_col]), size=len(y_real)))
    n_ood = max(int(0.22 * len(y_real)), 35)
    ood_idx = order[-n_ood:]
    train_pool = order[:-n_ood]

    rng.shuffle(train_pool)
    sub_order = train_pool[np.argsort(x_cont[train_pool, (split_col + 2) % x_cont.shape[1]] + rng.normal(0, 0.5, size=len(train_pool)))]
    props = np.array([0.28, 0.22, 0.20, 0.17, 0.13])[:k_clients]
    props = props / props.sum()
    cuts = np.cumsum((props * len(sub_order)).astype(int))[:-1]
    client_indices = np.split(sub_order, cuts)

    med = np.median(x_cont[sub_order], axis=0)
    xs_bin, xs_cont, ys = [], [], []
    for cid, c_idx in enumerate(client_indices):
        xc = x_cont[c_idx].copy()
        yc = y_real[c_idx].copy()
        xb = (xc > med).astype(float)
        if add_site_proxies:
            p1 = rng.binomial(1, np.where(yc == 1, 0.82, 0.18)).astype(float) if cid in (0, 1) else rng.binomial(1, 0.50, size=len(yc)).astype(float)
            p2 = rng.binomial(1, np.where(yc == 1, 0.85, 0.15)).astype(float) if cid == 0 else rng.binomial(1, 0.50, size=len(yc)).astype(float)
            xb = np.column_stack([xb, p1, p2])
            xc = np.column_stack([xc, p1, p2])
        xs_bin.append(xb)
        xs_cont.append(xc)
        ys.append(yc)

    x_ood_c = x_cont[ood_idx].copy()
    y_ood = y_real[ood_idx].copy()
    if add_site_proxies:
        op1 = rng.binomial(1, np.where(y_ood == 1, 0.18, 0.82)).astype(float)
        op2 = rng.binomial(1, np.where(y_ood == 1, 0.15, 0.85)).astype(float)
        x_ood_c = np.column_stack([x_ood_c, op1, op2])

    return xs_bin, xs_cont, ys, x_ood_c, y_ood


def fit_eval_ood(xs_cont: List[np.ndarray], ys: List[np.ndarray], x_ood_c: np.ndarray, y_ood: np.ndarray, sel: Set[int]) -> Tuple[float, float]:
    x_tr = np.vstack(xs_cont)
    y_tr = np.concatenate(ys)
    if not sel:
        prev = float(np.mean(y_tr))
        return 0.50, float(brier_score_loss(y_ood, np.full_like(y_ood, prev, dtype=float)))
    cols = sorted(sel)
    mu = x_tr[:, cols].mean(axis=0)
    sd = np.where(x_tr[:, cols].std(axis=0) < 1e-8, 1.0, x_tr[:, cols].std(axis=0))
    clf = LogisticRegression(C=0.5, max_iter=500)
    clf.fit((x_tr[:, cols] - mu) / sd, y_tr)
    prob = clf.predict_proba((x_ood_c[:, cols] - mu) / sd)[:, 1]
    return float(roc_auc_score(y_ood, prob)), float(brier_score_loss(y_ood, prob))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    priors_bundle = json.loads((DATA_DIR / "priors" / "cleaned_priors_all.json").read_text(encoding="utf-8"))
    real_priors = priors_bundle["real_public"]

    diab = load_diabetes()
    bc = load_breast_cancer()
    bc_keep = ["mean_radius", "mean_texture", "mean_smoothness", "mean_compactness", "mean_concavity",
               "mean_symmetry", "mean_fractal_dimension", "radius_error", "texture_error"]
    all_bc_12 = ["mean_radius", "mean_texture", "mean_perimeter", "mean_area", "mean_smoothness",
                 "mean_compactness", "mean_concavity", "mean_concave_points", "mean_symmetry",
                 "mean_fractal_dimension", "radius_error", "texture_error"]
    x_bc = bc.data[:, [all_bc_12.index(k) for k in bc_keep]]
    wn = load_wine()
    w_names = ["alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols",
               "flavanoids", "nonflavanoid_phenols", "proanthocyanins", "color_intensity",
               "hue", "od280_od315_of_diluted_wines", "proline"]

    datasets = [
        ("Diabetes-Clinical(N=442)", diab.data, (diab.target > np.median(diab.target)).astype(float), list(diab.feature_names), "diabetes_progression", 0),
        ("BreastCancer-Pathology(N=569)", x_bc, (bc.target == 0).astype(float), bc_keep, "breast_cancer", 1),
        ("Wine-Biochem-UltraSmall(N=178)", wn.data, (wn.target == 0).astype(float), w_names, "wine_cultivar", 4),
    ]

    summary_rows: List[dict] = []
    for ds_name, x_c, y_r, f_names, p_key, sp_col in datasets:
        for add_proxies in (False, True):
            mode = "Real+SiteConf" if add_proxies else "Pure-Real"
            names = f_names + (["HospitalBatchA", "ReferralCodeB"] if add_proxies else [])
            n_feat = len(names)
            p_vec = load_prior_vector(real_priors, p_key, names)
            if add_proxies:
                p_vec[n_feat - 2] = 1.0  # Adversarial LLM hallucination on HospitalBatchA!

            methods = ["All-Features", "L1-FedPool", "FedLCS-maj", "FedPC-Fisher", "Q-FedCMH(noPrior)", "FedQ-Prior(Ours-V2)"]
            aucs = {m: [] for m in methods}
            briers = {m: [] for m in methods}
            s_hist = {m: [] for m in methods}

            for seed in range(15):
                rng = np.random.default_rng(seed + 500)
                xs_b, xs_c, ys, x_ood_c, y_ood = split_noniid_ood(x_c, y_r, sp_col, 5, rng, add_proxies)
                if len(np.unique(y_ood)) < 2:
                    continue
                x_all = np.vstack(xs_c)
                y_all = np.concatenate(ys)
                mu, sd = x_all.mean(0), np.where(x_all.std(0) < 1e-8, 1.0, x_all.std(0))
                l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.25, random_state=seed).fit((x_all - mu) / sd, y_all)
                sel_l1 = {j for j in range(n_feat) if abs(l1.coef_[0, j]) > 0.05}

                sels = {
                    "All-Features": set(range(n_feat)),
                    "L1-FedPool": sel_l1,
                    "FedLCS-maj": fedlcs_majority(xs_b, ys),
                    "FedPC-Fisher": fedpc_fisher(xs_b, ys),
                    "Q-FedCMH(noPrior)": q_fedcmh_no_prior(xs_b, ys),
                    "FedQ-Prior(Ours-V2)": fedq_prior(xs_b, ys, p_vec),
                }
                for m, s in sels.items():
                    auc, br = fit_eval_ood(xs_c, ys, x_ood_c, y_ood, s)
                    aucs[m].append(auc)
                    briers[m].append(br)
                    s_hist[m].append(s)

            ref = np.array(aucs["FedQ-Prior(Ours-V2)"])
            print(f"\n=== [{ds_name}] ({mode}) ===")
            for m in methods:
                a = np.array(aucs[m])
                b = np.array(briers[m])
                jac = jaccard_stability(s_hist[m])
                nf = float(np.mean([len(s) for s in s_hist[m]]))
                _, pv = ttest_rel(ref, a) if m != "FedQ-Prior(Ours-V2)" else (0.0, 1.0)
                print(f"  {m:21s} | OOD_AUC={a.mean():.4f} (p={pv:.3f}) | Brier={b.mean():.4f} | Jaccard={jac:.3f} | Feat={nf:.1f}/{n_feat}")
                summary_rows.append({
                    "dataset": ds_name,
                    "mode": mode,
                    "method": m,
                    "ood_auc": round(float(a.mean()), 4),
                    "brier": round(float(b.mean()), 4),
                    "jaccard_stability": round(jac, 4),
                    "avg_selected": round(nf, 2),
                })

    out_csv = RESULTS_DIR / "real_public_ood.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved real-data OOD results to {out_csv}")


if __name__ == "__main__":
    main()
