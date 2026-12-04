"""Generate 4 V3 Clean-Room CCF-A publication-quality figures (300 DPI PNG + Vector PDF)
strictly from verified CSV/JSON experimental outputs in `results/` (ZERO hardcoded values!).

Figures:
- fig1_theory_validation: 3-panel (a) Theorem 1 H1 Power K=2..32 (pure asymptotic theory vs MC),
  (b) Theorem 1 Remark H0 Finite-Sample Type-I Calibration K=2..32,
  (c) Theorem 2(a) Bilateral Gate (Spurious/SignRev rejection + +-20% True Feature retention).
- fig2_microsilo_killer: 2-panel (a) Micro-silo K=5..30 MB-F1 across all 8 methods (incl. 1-df baselines),
  (b) Adversarial Local Spurious Leakage Rate (%) across K=5..30.
- fig3_sota_and_ablation: 2-panel (a) Fair Continuous Nonlinear SEM Head-to-Head vs Full-Strength KDD'26 DC-FNCD,
  (b) Per-Domain Ablation across Standard (45T), Zero-Leakage (39T), and Obfuscated CHILD (6T) with Prior Controls.
- fig4_eb_safety_and_clinical_ood: 2-panel (a) Theorem 2(b) Empirical-Bayes Zero-Negative-Transfer vs Naive Fixed Thresholds,
  (b) Forward-Clinical Real-Data OOD AUC with Bootstrap 95% CIs (UCI 4-Hospitals + Diabetes).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
})

COLORS = {
    "FedEB-MB": "#D55E00",        # Vermilion highlight
    "Q-FedCMH-MB": "#0072B2",     # Deep Ocean Blue
    "Oracle": "#882255",          # Wine Purple
    "RandomPrior": "#CC79A7",     # Muted Pink/Magenta
    "DC-FNCD": "#009E73",         # Bluish Green
    "FedFE-Logit": "#E69F00",     # Amber
    "FedIVW-OR": "#AA7700",       # Ochre
    "FedPC-Fisher": "#56B4E9",    # Sky Blue
    "FedPC-SumG2": "#336699",     # Steel Blue
    "FedLCS": "#7F7F7F",          # Neutral Gray
    "Central-Strat": "#2B2B2B",   # Charcoal
    "L1-FedPool": "#E69F00",      # Amber
    "All-Features": "#999999",    # Light Gray
}


def save_both(fig: plt.Figure, stem: str, artifact_dir: Path | None) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_path, artifact_dir / f"{stem}.png")
    plt.close(fig)
    print(f"Saved {png_path.name} & {pdf_path.name}")


def plot_fig1_theory(artifact_dir: Path | None) -> None:
    data = json.loads((RESULTS_DIR / "v3_theory_verification.json").read_text(encoding="utf-8"))
    th1 = data["theorem1"]
    th2 = data["theorem2"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.1))
    k_arr = np.array(th1["K"])

    # Panel (a): Theorem 1 H1 Power across ALL K=2..32 (Pure Asymptotic Theory vs MC)
    ax1.plot(k_arr, th1["theoretical_h1"]["cmh"], "-", color=COLORS["FedEB-MB"], lw=2.2, label="1-df CMH Theory (Asympt.)")
    ax1.scatter(k_arr, th1["empirical_h1"]["cmh"], color=COLORS["FedEB-MB"], s=36, zorder=5, marker="o", label="1-df CMH Empirical (MC)")
    ax1.plot(k_arr, th1["empirical_h1"]["fe_logit"], ":", color=COLORS["FedFE-Logit"], lw=1.6, marker="s", ms=4, label="1-df FE-Logit Empirical")

    ax1.plot(k_arr, th1["theoretical_h1"]["sumg2"], "-.", color=COLORS["FedPC-SumG2"], lw=1.9, label="Sum-$G^2$ Theory ($K\\cdot M$ DoF)")
    ax1.scatter(k_arr, th1["empirical_h1"]["sumg2"], color=COLORS["FedPC-SumG2"], s=30, zorder=4, marker="^", label="Sum-$G^2$ Empirical (MC)")
    ax1.plot(k_arr, th1["empirical_h1"]["fisher"], "--", color=COLORS["FedPC-Fisher"], lw=1.7, marker="v", ms=4.5, label="Fisher Empirical ($2K$ DoF)")

    ax1.plot(k_arr, th1["theoretical_h1"]["vote"], ":", color=COLORS["FedLCS"], lw=2.0, label="Majority Vote Theory")
    ax1.scatter(k_arr, th1["empirical_h1"]["vote"], color=COLORS["FedLCS"], s=28, zorder=4, marker="D")

    ax1.set_xlabel("Federated Silos $K$ (Fixed $N=3200, \\alpha=0.05$)")
    ax1.set_ylabel("Empirical / Asymptotic Power ($H_1$)")
    ax1.set_title("(a) Thm. 1: Scale Invariance vs. DoF Inflation")
    ax1.set_ylim(-0.04, 1.05)
    ax1.legend(loc=(0.35, 0.49), frameon=True, framealpha=0.95, fontsize=6.7)

    # Panel (b): Theorem 1 Remark — H0 Finite-Sample Type-I Error Calibration across ALL K=2..32!
    ax2.axhline(0.05, color="#111111", linestyle="--", lw=1.4, label="Nominal $\\alpha = 0.05$")
    ax2.plot(k_arr, th1["empirical_h0_type1"]["sumg2"], "-^", color="#B22222", lw=2.2, ms=6, label="Sum-$G^2$ ($H_0$ Sparse Inflation!)")
    ax2.plot(k_arr, th1["empirical_h0_type1"]["fisher"], "--v", color=COLORS["FedPC-Fisher"], lw=1.8, ms=5, label="Fisher Meta ($H_0$)")
    ax2.plot(k_arr, th1["empirical_h0_type1"]["fe_logit"], ":s", color=COLORS["FedFE-Logit"], lw=1.8, ms=5, label="1-df FE-Logit ($H_0$)")
    ax2.plot(k_arr, th1["empirical_h0_type1"]["cmh"], "-o", color=COLORS["FedEB-MB"], lw=2.4, ms=6, label="1-df CMH (Exact Calib.)")
    ax2.fill_between(k_arr, 0.05, th1["empirical_h0_type1"]["sumg2"],
                     where=np.array(th1["empirical_h0_type1"]["sumg2"]) > 0.05,
                     color="#B22222", alpha=0.12)
    ax2.set_xlabel("Federated Silos $K$ ($n_k/M = 400 \\to 25$)")
    ax2.set_ylabel("Empirical Type-I Error Rate ($H_0$)")
    ax2.set_title("(b) Thm. 1 Remark: $H_0$ Finite-Sample Calibration")
    ax2.set_ylim(0.0, 0.24)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.4)

    # Panel (c): Theorem 2(a) Bilateral Tolerance-Aware Homogeneity Gate
    n_tot = np.array(th2["n_totals"])
    ax3.plot(n_tot, np.array(th2["spurious_no_gate"]) * 100, "--^", color="#B22222", lw=1.9, ms=5, label="Spurious Leak (w/o Gate)")
    ax3.plot(n_tot, np.array(th2["spurious_v3_gate"]) * 100, "-o", color=COLORS["FedEB-MB"], lw=2.4, ms=5.5, label="Spurious Leak (V3 Tol-Gate)")
    ax3.plot(n_tot, np.array(th2["signrev_v3_gate"]) * 100, ":d", color="#CC79A7", lw=2.0, ms=5, label="Sign-Rev Leak (V3 Tol-Gate)")
    ax3.plot(n_tot, np.array(th2["truehet_naive_q_retain"]) * 100, "--s", color="#444444", lw=1.9, ms=5, label="True($\\pm 20\\%$) Retain: Naive $p_Q$")
    ax3.plot(n_tot, np.array(th2["truehet_v3_gate_retain"]) * 100, "-*", color=COLORS["DC-FNCD"], lw=2.4, ms=7.5, label="True($\\pm 20\\%$) Retain: V3 Tol-Gate")
    ax3.set_xlabel("Total Sample Size $N$ ($K=5$ Silos)")
    ax3.set_ylabel("Admission / Retention Rate (%)")
    ax3.set_title("(c) Thm. 2(a): Bilateral Homogeneity Gate")
    ax3.set_ylim(-5, 108)
    ax3.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout(pad=1.2)
    save_both(fig, "fig1_theory_validation", artifact_dir)


def plot_fig2_microsilo_killer(artifact_dir: Path | None) -> None:
    rows = list(csv.DictReader((RESULTS_DIR / "v3_microsilo_scaling.csv").open(encoding="utf-8")))
    ks = sorted({int(r["K"]) for r in rows})

    series_cfg = [
        ("FedEB-MB(LLMPrior)", "FedEB-MB (Ours, LLM)", COLORS["FedEB-MB"], "-o", 2.6),
        ("Q-FedCMH-MB(noPrior)", "Q-FedCMH-MB (w/o Prior)", COLORS["Q-FedCMH-MB"], "--s", 2.1),
        ("FedFE-Logit-MB", "FedFE-Logit-MB (1-df)", COLORS["FedFE-Logit"], "-.^", 1.8),
        ("FedIVW-OR-MB", "FedIVW-OR-MB (1-df)", COLORS["FedIVW-OR"], ":d", 1.8),
        ("Central-StratCMH-MB", "Central-StratCMH-MB", COLORS["Central-Strat"], ":v", 1.7),
        ("FedPC-Fisher-MB", "FedPC-Fisher-MB", COLORS["FedPC-Fisher"], "-p", 1.9),
        ("FedLCS-MB", "FedLCS-MB (Vote)", COLORS["FedLCS"], "--x", 2.0),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))
    x_labels = [f"K={k}\n($n_k\\approx${1800//k})" for k in ks]
    x_pos = np.arange(len(ks))

    for key, label, col, style, lw in series_cfg:
        vals = [float(next(r["mean_mb_f1"] for r in rows if int(r["K"]) == k and r["method"] == key)) for k in ks]
        ax1.plot(x_pos, vals, style, color=col, lw=lw, ms=6.0, label=label)

    t_rej_max = max(float(r["true_mb_gate_false_reject"]) for r in rows) * 100
    t_rej_k30 = float(next(r["true_mb_gate_false_reject"] for r in rows if int(r["K"]) == ks[-1])) * 100
    ax1.annotate(f"True MB False-Reject:\n$\\leq${t_rej_max:.2f}% ({t_rej_k30:.2f}% at K=30)",
                 xy=(3, 0.834), xytext=(1.35, 0.87),
                 arrowprops=dict(arrowstyle="->", color=COLORS["FedEB-MB"], lw=1.1),
                 fontsize=7.6, fontweight="bold", color=COLORS["FedEB-MB"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5EE", ec=COLORS["FedEB-MB"], lw=0.8))

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("Mean Markov Blanket $F_1$ (45 Targets)")
    ax1.set_xlabel("Micro-Silo Fragmentation ($N=1800, \\pm 20\\%$ Amp. Hetero)")
    ax1.set_title("(a) Unified MB Recovery Across Micro-Silo Scaling")
    ax1.set_ylim(-0.02, 0.96)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2, fontsize=7.2)

    bar_methods = [
        ("FedPC-Fisher-MB", "FedPC-Fisher", COLORS["FedPC-Fisher"]),
        ("FedFE-Logit-MB", "FedFE-Logit (1-df)", COLORS["FedFE-Logit"]),
        ("FedIVW-OR-MB", "FedIVW-OR (1-df)", COLORS["FedIVW-OR"]),
        ("Central-StratCMH-MB", "Central-StratCMH", COLORS["Central-Strat"]),
        ("Q-FedCMH-MB(noPrior)", "Q-FedCMH (Ours)", COLORS["Q-FedCMH-MB"]),
        ("FedEB-MB(LLMPrior)", "FedEB-MB (Ours)", COLORS["FedEB-MB"]),
    ]
    width = 0.13
    for idx, (mkey, mlabel, mcol) in enumerate(bar_methods):
        leaks = [float(next(r["spurious_leak_rate"] for r in rows if int(r["K"]) == k and r["method"] == mkey)) * 100 for k in ks]
        offset = (idx - 2.5) * width
        ax2.bar(x_pos + offset, leaks, width=width, color=mcol, label=mlabel, edgecolor="white", linewidth=0.5)
        if mkey == "FedEB-MB(LLMPrior)":
            for xp, lk in zip(x_pos + offset, leaks):
                ax2.text(xp, lk + 2.2, f"{lk:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=mcol)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylabel("Local Spurious Admission Rate (%, 90 runs/K)")
    ax2.set_xlabel("Micro-Silo Fragmentation (Adversarial $\\pi_{\\mathrm{spur}}=1$)")
    ax2.set_title("(b) Adversarial Hallucination & Confounder Leakage")
    ax2.set_ylim(0, 134)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=3, fontsize=7.0)

    fig.tight_layout(pad=1.3)
    save_both(fig, "fig2_microsilo_killer", artifact_dir)


def plot_fig3_sota_and_ablation(artifact_dir: Path | None) -> None:
    sota_bin_path = RESULTS_DIR / "sota_dcfncd_binary_comparison.csv"
    sota_cont_path = RESULTS_DIR / "sota_dcfncd_comparison.csv"
    main_rows = list(csv.DictReader((RESULTS_DIR / "v3_main_and_blind_benchmarks.csv").open(encoding="utf-8")))
    if not sota_bin_path.exists() or not sota_cont_path.exists():
        print("Skipping fig3_sota_and_ablation (missing SOTA comparison CSVs)")
        return
    bin_rows = list(csv.DictReader(sota_bin_path.open(encoding="utf-8")))
    cont_rows = list(csv.DictReader(sota_cont_path.open(encoding="utf-8")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"width_ratios": [1.08, 1.32]})

    # Panel (a): Dual-Modality Head-to-Head vs Full-Strength Official KDD'26 DC-FNCD (n_perm=200, ZERO hardcoding!)
    x_labels_a = ["CHILD\n(Bin, 6T)", "Sepsis-18\n(Bin, 14T)", "Grid-18\n(Bin, 13T)", "All 33T\n(Binary)", "All 33T\n(Cont. SEM)"]
    sota_methods = [
        ("FedLCS-MB", "FedLCS-MB", "FedLCS-MB", COLORS["FedLCS"]),
        ("FedPC-Fisher-MB", "FedPC-Fisher-MB", "FedPC-Fisher-MB", COLORS["FedPC-Fisher"]),
        ("DC-FNCD(KDD26,Bin,Default)", "DC-FNCD(KDD26,Cont,Default)", "DC-FNCD (KDD'26, Full)", COLORS["DC-FNCD"]),
        ("Q-FedCMH-MB(noPrior)", "Q-FedCMH-MB(noPrior)", "Q-FedCMH-MB (noPrior)", COLORS["Q-FedCMH-MB"]),
        ("FedEB-MB(LLMPrior)", "FedEB-MB(LLMPrior)", "FedEB-MB (Ours)", COLORS["FedEB-MB"]),
    ]

    def _mean_target_f1(rows_list, mkey, dom=None):
        sub = [r for r in rows_list if r["method"] == mkey and (dom is None or r["network"] == dom)]
        tgs = sorted({(r["network"], r["target"]) for r in sub})
        return float(np.mean([np.mean([float(r["mb_f1"]) for r in sub if (r["network"], r["target"]) == tk]) for tk in tgs]))

    xa = np.arange(len(x_labels_a))
    wa = 0.15
    for idx, (m_bin, m_cont, mlbl, mcol) in enumerate(sota_methods):
        vals = [
            _mean_target_f1(bin_rows, m_bin, "CHILD"),
            _mean_target_f1(bin_rows, m_bin, "SepsisAKI-18"),
            _mean_target_f1(bin_rows, m_bin, "SmartGridFault-18"),
            _mean_target_f1(bin_rows, m_bin, None),
            _mean_target_f1(cont_rows, m_cont, None),
        ]
        rects = ax1.bar(xa + (idx - 2.0) * wa, vals, width=wa, color=mcol, label=mlbl, edgecolor="white", lw=0.5)
        if mlbl in ("FedEB-MB (Ours)", "DC-FNCD (KDD'26, Full)"):
            for r in rects:
                ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.010, f"{r.get_height():.2f}",
                         ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=mcol)

    ax1.axvline(3.5, color="#555555", linestyle=":", lw=1.2)
    ax1.text(3.58, 0.94, "Modality\nBoundary", fontsize=6.8, color="#444444", style="italic")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(x_labels_a, fontsize=7.8)
    ax1.set_ylim(0.35, 1.07)
    ax1.set_ylabel("Target-Mean Markov Blanket $F_1$")
    ax1.set_title("(a) Dual-Modality vs. Official KDD'26 DC-FNCD ($n_{perm}=200$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.7, ncol=2)

    # Panel (b): All 7 Benchmark Slices (Standard 45T + Zero-Leakage 39T + Obfuscated CHILD 6T)
    slices = [
        ("Standard-3-Networks(45T)", "child", "CHILD\n(6T)"),
        ("Standard-3-Networks(45T)", "alarm", "ALARM\n(17T)"),
        ("Standard-3-Networks(45T)", "insurance", "INSUR.\n(22T)"),
        ("ZeroLeakage-3-Domains(35+T)", "sepsis_aki_18", "Sepsis-18\n(14T, ZL)"),
        ("ZeroLeakage-3-Domains(35+T)", "sme_credit_18", "SME-18\n(12T, ZL)"),
        ("ZeroLeakage-3-Domains(35+T)", "smartgrid_fault_18", "Grid-18\n(13T, ZL)"),
        ("CHILD-Obfuscated-X01..X20(6T)", "child_obf", "CHILD-Obf\n(X01..20)"),
    ]
    abl_methods = [
        ("FedLCS-MB", "FedLCS-MB", COLORS["FedLCS"]),
        ("FedPC-Fisher-MB", "FedPC-Fisher-MB", COLORS["FedPC-Fisher"]),
        ("FedEB-MB(RandomPrior)", "FedEB (RandPrior)", COLORS["RandomPrior"]),
        ("Q-FedCMH-MB(noPrior)", "Q-FedCMH (noPrior)", COLORS["Q-FedCMH-MB"]),
        ("FedEB-MB(LLMPrior)", "FedEB-MB (LLMPrior)", COLORS["FedEB-MB"]),
        ("FedEB-MB(OraclePrior)", "FedEB (Oracle)", COLORS["Oracle"]),
    ]
    xb = np.arange(len(slices))
    wb = 0.13
    for idx, (mkey, mlbl, mcol) in enumerate(abl_methods):
        means = []
        for grp, net, _ in slices:
            sub = [r for r in main_rows if r["group"] == grp and r["network"] == net and r["method"] == mkey]
            tgs = sorted({r["target"] for r in sub})
            means.append(float(np.mean([np.mean([float(r["mb_f1"]) for r in sub if r["target"] == t]) for t in tgs])))
        ax2.bar(xb + (idx - 2.5) * wb, means, width=wb, color=mcol, label=mlbl, edgecolor="white", lw=0.5)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[2] for s in slices], fontsize=7.8)
    ax2.set_ylim(0.45, 0.99)
    ax2.set_ylabel("Target-Mean Markov Blanket $F_1$")
    ax2.set_title("(b) 84-Target Unified MB & Prior-Control Ablation")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=3, fontsize=6.9)

    fig.tight_layout(pad=1.3)
    save_both(fig, "fig3_sota_and_ablation", artifact_dir)


def plot_fig4_eb_and_clinical_ood(artifact_dir: Path | None) -> None:
    th2 = json.loads((RESULTS_DIR / "v3_theory_verification.json").read_text(encoding="utf-8"))["theorem2"]
    clin_rows = list(csv.DictReader((RESULTS_DIR / "v3_real_clinical_ood.csv").open(encoding="utf-8")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.3), gridspec_kw={"width_ratios": [0.95, 1.35]})

    # Panel (a): Theorem 2(b) Empirical-Bayes Zero-Negative-Transfer vs Naive Fixed Thresholds
    p_grid = np.array(th2["p_grid"])
    eb_c = np.array(th2["eb_curve_r08"])
    nv_c = np.array(th2["naive_curve_r08"])
    w1_c = np.array(th2["eb_w1_r08"])

    ax1.axhline(0.0, color="#222222", linestyle="--", lw=1.2)
    ax1.plot(p_grid, nv_c, "--^", color="#B22222", lw=2.1, ms=6, label="Naive Fixed Thresholds (0.03 / 0.15)")
    ax1.plot(p_grid, eb_c, "-o", color=COLORS["FedEB-MB"], lw=2.5, ms=6.5, label="FedEB-MB (EB Budget-Conserving)")
    ax1.fill_between(p_grid, nv_c, eb_c, where=eb_c > nv_c, color=COLORS["FedEB-MB"], alpha=0.12, label="Prevented Negative Transfer")

    ax1_r = ax1.twinx()
    ax1_r.plot(p_grid, w1_c, ":s", color=COLORS["Q-FedCMH-MB"], lw=1.7, ms=4.5, alpha=0.85, label="Adaptive EB Weight $\\bar{w}_1$")
    ax1_r.set_ylabel("Mean Adaptive EB Weight $\\bar{w}_1$", color=COLORS["Q-FedCMH-MB"], fontsize=8.8)
    ax1_r.tick_params(axis="y", labelcolor=COLORS["Q-FedCMH-MB"])
    ax1_r.spines["top"].set_visible(False)
    ax1_r.set_ylim(0.85, 2.55)
    ax1_r.grid(False)

    ax1.set_xlabel("Semantic Prior Precision $P_\\pi$ (Recall $R_\\pi = 0.8$)")
    ax1.set_ylabel("Net $\\Delta F_1$ over Unweighted Base")
    ax1.set_title("(a) Thm. 2(b): EB Zero-Negative-Transfer Calibration")
    ax1.set_ylim(-0.088, 0.042)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, framealpha=0.93, fontsize=7.1)

    # Panel (b): Forward-Clinical Real-Data OOD Generalization (Bootstrap 95% CI error bars!)
    scenarios = [
        ("UCI-4Hosp-DirectK3-13F", "Pure-Natural-LOHO", "UCI Direct K=3\n(Pure Natural)"),
        ("UCI-4Hosp-WardK9-13F", "Pure-Natural-LOHO", "UCI Wards K=9\n(Pure Natural)"),
        ("UCI-4Hosp-WardK9-13F", "Adversarial-SiteArtifact-StressTest", "UCI Wards K=9\n(Adv. Stress)"),
        ("Diabetes-Clinical-1Yr", "Pure-Natural-Clinical", "Diabetes 1-Yr\n(Pure Natural)"),
        ("Diabetes-Clinical-1Yr", "Adversarial-SiteArtifact-StressTest", "Diabetes 1-Yr\n(Adv. Stress)"),
    ]
    comp_m = [
        ("All-Features", "All-Features", "#B0BEC5"),
        ("L1-FedPool", "L1-FedPool", COLORS["L1-FedPool"]),
        ("FedLCS-MB", "FedLCS-MB", "#546E7A"),
        ("FedPC-Fisher-MB", "FedPC-Fisher-MB", COLORS["FedPC-Fisher"]),
        ("FedFE-Logit-MB", "FedFE-Logit-MB", COLORS["FedIVW-OR"]),
        ("FedEB-MB(LLMPrior)", "FedEB-MB (Ours)", COLORS["FedEB-MB"]),
    ]
    xb = np.arange(len(scenarios))
    wb = 0.13
    for idx, (mkey, mlbl, mcol) in enumerate(comp_m):
        vals, err_lo, err_hi = [], [], []
        for ds, mode, _ in scenarios:
            r = next(row for row in clin_rows if row["dataset"] == ds and row["mode"] == mode and row["method"] == mkey)
            v = float(r["mean_ood_auc"])
            lo = max(0.0, v - float(r["auc_ci_lo"]))
            hi = max(0.0, float(r["auc_ci_hi"]) - v)
            vals.append(v)
            err_lo.append(lo)
            err_hi.append(hi)
        rects = ax2.bar(
            xb + (idx - 2.5) * wb, vals, width=wb, color=mcol, label=mlbl,
            edgecolor="white", lw=0.5, yerr=[err_lo, err_hi],
            error_kw=dict(ecolor="#333333", lw=0.7, capsize=1.8, capthick=0.7),
        )
        if mkey == "FedEB-MB(LLMPrior)":
            for r, hi in zip(rects, err_hi):
                ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + hi + 0.012, f"{r.get_height():.2f}",
                         ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=mcol)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[2] for s in scenarios], fontsize=7.8)
    ax2.set_ylim(0.42, 1.07)
    ax2.set_ylabel("Unseen-Center OOD ROC-AUC (95% Boot CI)")
    ax2.set_title("(b) Forward-Clinical Real-Data OOD (Zero Pooling)")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=3, fontsize=7.0)

    fig.tight_layout(pad=1.3)
    save_both(fig, "fig4_eb_safety_and_clinical_ood", artifact_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=None)
    args = parser.parse_args()

    plot_fig1_theory(args.artifact_dir)
    plot_fig2_microsilo_killer(args.artifact_dir)
    plot_fig3_sota_and_ablation(args.artifact_dir)
    plot_fig4_eb_and_clinical_ood(args.artifact_dir)


if __name__ == "__main__":
    main()
