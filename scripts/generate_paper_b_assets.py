"""Generate verified vector PDF figures (Figs. 2-5) for Paper B from frozen S1+S2 JSON results.

Figure 1 (`fig1_method_schematic.pdf`) is generated separately by `scripts/generate_method_schematic.py`.
All text sizes are tuned so rendered PDF minimum font size stays >= 6.5 pt at cas-sc textwidth (~16.5 cm).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"

# Okabe-Ito colorblind-safe palette
OKABE_BLUE = "#0072B2"
OKABE_ORANGE = "#E69F00"
OKABE_VERM = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_PURPLE = "#CC79A7"
OKABE_SKY = "#56B4E9"
OKABE_GRAY = "#4D4D4D"
OKABE_NAVY = "#003F5C"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.4,
            "ytick.labelsize": 9.4,
            "legend.fontsize": 8.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def make_fig2_burgers(m2: dict, m3: dict, m4: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.95))

    # Panel A: Milestone 2 (2000 ep, weight_mode0=True)
    schemes_a = ["uniform", "rad", "unsigned_grad", "signed_comp", "signed_comp_energy"]
    labels_a = ["Uniform", "RAD", "Unsigned\nGrad", "Signed\nComp", "Signed\n+ Energy"]
    x = np.arange(len(schemes_a))
    w = 0.34

    ax = axes[0]
    ev_id = [m2["schemes"][s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["mean"] for s in schemes_a]
    ev_id_s = [m2["schemes"][s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["std"] for s in schemes_a]
    ev_ood = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["mean"] for s in schemes_a]
    ev_ood_s = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["std"] for s in schemes_a]
    bn_id = [m2["schemes"][s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["B_norm"]["mean"] for s in schemes_a]
    bn_ood = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["B_norm"]["mean"] for s in schemes_a]

    ax.bar(x - w / 2, ev_id, w, yerr=ev_id_s, capsize=3, color=OKABE_BLUE, label=r"$e_{\mathrm{var}}$ (Int)")
    ax.bar(x + w / 2, ev_ood, w, yerr=ev_ood_s, capsize=3, color=OKABE_VERM, label=r"$e_{\mathrm{var}}$ (Bnd)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(
        x - w / 2, bn_id, "o-", color=OKABE_GREEN, linewidth=1.7, markersize=6,
        markeredgecolor="white", markeredgewidth=0.9, label=r"$B_{\mathrm{norm}}$ (Int)", zorder=5,
    )
    ax2.plot(
        x + w / 2, bn_ood, "s--", color=OKABE_ORANGE, linewidth=1.7, markersize=6,
        markeredgecolor="white", markeredgewidth=0.9, label=r"$B_{\mathrm{norm}}$ (Bnd)", zorder=5,
    )
    ax2.axhline(0.0, color=OKABE_GRAY, linewidth=0.9, linestyle=":")
    ax2.set_ylabel(r"Radial norm bias $B_{\mathrm{norm}}$")
    ax2.set_ylim(-0.26, 0.14)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel(r"Relative variance error $e_{\mathrm{var}}$")
    ax.set_ylim(0.0, 0.82)
    ax.set_title("(a) Five-scheme ablation (2000 ep, mode-0 weighted)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=8.4)

    # Panel B: De-confounded Panel B (3000 ep, weight_mode0=False, ALL 5 schemes incl. RBA & Unsigned Grad!)
    ax = axes[1]
    p3c = m3["part_3c_burgers_mode0_fix"]["schemes"]
    p4a = m4["part_4a_burgers_deconfound_overshoot_dwr"]["panel_b_added_schemes"]
    all_b = {**p3c, **p4a}
    schemes_b = ["uniform", "rba", "unsigned_grad", "signed_comp", "signed_comp_energy"]
    labels_b = ["Uniform", "RBA", "Unsigned\nGrad", "Signed\nComp", "Signed\n+ Energy"]
    xb = np.arange(len(schemes_b))
    wb = 0.34

    evb_id = [all_b[s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["mean"] for s in schemes_b]
    evb_id_s = [all_b[s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["std"] for s in schemes_b]
    evb_ood = [all_b[s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["mean"] for s in schemes_b]
    evb_ood_s = [all_b[s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["std"] for s in schemes_b]

    b1 = ax.bar(xb - wb / 2, evb_id, wb, yerr=evb_id_s, capsize=3, color=OKABE_BLUE, label="Int ($\\nu=0.04, \\sigma=0.15$)")
    b2 = ax.bar(xb + wb / 2, evb_ood, wb, yerr=evb_ood_s, capsize=3, color=OKABE_VERM, label="Bnd ($\\nu=0.02, \\sigma=0.20$)")

    # Symmetric numeric labels on BOTH Int and Bnd bars
    for bar, err in zip(b1, evb_id_s):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + err + 0.012, f"{h:.3f}",
                ha="center", va="bottom", fontsize=7.6, rotation=90)
    for bar, err in zip(b2, evb_ood_s):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + err + 0.012, f"{h:.3f}",
                ha="center", va="bottom", fontsize=7.6, rotation=90)

    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b)
    ax.set_ylabel(r"Relative variance error $e_{\mathrm{var}}$")
    ax.set_ylim(0.0, 0.72)
    ax.set_title(r"(b) De-confounded Panel B (3000 ep, mode-0 unweighted)")
    ax.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.92, fontsize=8.4)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_burgers_radial_contraction.pdf")
    plt.close(fig)


def make_fig3_dwr(e12: dict, s4: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.25))

    # Panel A: E12 Part A I_dir vs I_fb across representative truncation shells
    ax = axes[0]
    cases = [
        ("burgers", "Kt3_P2_J55", "Q_st", "Burgers\n(3,2) $Q_{\\mathrm{st}}$"),
        ("burgers", "Kt5_P1_J16", "Q_st", "Burgers\n(5,1) $Q_{\\mathrm{st}}$"),
        ("burgers", "Kt5_P1_J16", "Q_T", "Burgers\n(5,1) $Q_T$"),
        ("burgers", "Kt5_P2_J136", "Q_loc", "Burgers\n(5,2) $Q_{\\mathrm{loc}}$"),
        ("allen_cahn", "Kt3_P2_J55", "Q_st", "Allen\u2013Cahn\n(3,2) $Q_{\\mathrm{st}}$"),
        ("allen_cahn", "Kt3_P2_J55", "Q_T", "Allen\u2013Cahn\n(3,2) $Q_T$"),
        ("allen_cahn", "Kt5_P2_J136", "Q_T", "Allen\u2013Cahn\n(5,2) $Q_T$"),
        ("allen_cahn", "Kt5_P2_J136", "Q_loc", "Allen\u2013Cahn\n(5,2) $Q_{\\mathrm{loc}}$"),
    ]
    xc = np.arange(len(cases))
    w = 0.34
    i_dir = [e12["part_a_truncation_shells"][eq][cfg][q]["I_eff_direct"] for eq, cfg, q, _ in cases]
    i_fb = [e12["part_a_truncation_shells"][eq][cfg][q]["I_eff_with_fb"] for eq, cfg, q, _ in cases]

    ax.bar(xc - w / 2, i_dir, w, color=OKABE_ORANGE, label=r"Direct $I_{\mathrm{dir}}$ (no back-reaction)")
    ax.bar(xc + w / 2, i_fb, w, color=OKABE_BLUE, label=r"Net $I_{\mathrm{fb}}$ (with back-reaction)")
    ax.axhline(1.0, color=OKABE_GRAY, linestyle="--", linewidth=1.1, label="Exact effectivity ($I = 1$)")
    ax.axhline(0.0, color=OKABE_GRAY, linestyle=":", linewidth=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[3] for c in cases], fontsize=8.3, rotation=28, ha="right")
    ax.set_ylabel("DWR effectivity index")
    ax.set_ylim(-1.95, 4.35)
    ax.set_title(r"(a) Shell back-reaction correction ($I_{\mathrm{dir}}$ vs. $I_{\mathrm{fb}}$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.5)

    # Panel B: Panel B 12 CPU-seeded IC Nx=64 DWR audit (full-Hessian eta_NN^(2))
    ax = axes[1]
    dwr = s4["part_s4a_burgers_panelb_dwr_qoi"]["regimes"]
    entries = [
        ("ID_nu0.04_sig0.15", "uniform", "Q_st", "Int\nUnif $Q_{\\mathrm{st}}$"),
        ("ID_nu0.04_sig0.15", "signed_comp_energy", "Q_st", "Int\nS+E $Q_{\\mathrm{st}}$"),
        ("ID_nu0.04_sig0.15", "signed_comp_energy", "Q_loc", "Int\nS+E $Q_{\\mathrm{loc}}$"),
        ("OOD_nu0.02_sig0.20", "uniform", "Q_st", "Bnd\nUnif $Q_{\\mathrm{st}}$"),
        ("OOD_nu0.02_sig0.20", "signed_comp_energy", "Q_st", "Bnd\nS+E $Q_{\\mathrm{st}}$"),
        ("OOD_nu0.02_sig0.20", "signed_comp_energy", "Q_T", "Bnd\nS+E $Q_T$"),
    ]
    xe = np.arange(len(entries))
    bw = 0.25
    e1 = [abs(dwr[r][s]["dwr"][q]["eta_NN_adj"]) * 1e3 for r, s, q, _ in entries]
    e2 = [abs(dwr[r][s]["dwr"][q]["eta_NN_net"]) * 1e3 for r, s, q, _ in entries]
    ekt = [abs(dwr[r][s]["dwr"][q]["eta_Kt_net"]) * 1e3 for r, s, q, _ in entries]

    ax.bar(xe - bw, e1, bw, color=OKABE_SKY, label=r"$|\eta_{\mathrm{NN}}^{(1)}|$ (linear adjoint)")
    ax.bar(xe, e2, bw, color=OKABE_VERM, label=r"$|\eta_{\mathrm{NN}}^{(2)}|$ (tangent + Hessian)")
    ax.bar(xe + bw, ekt, bw, color=OKABE_GREEN, label=r"$|\eta_{K_t}^{\mathrm{net}}|$ ($K_t$ shell)")

    for i, (r, s, q, _) in enumerate(entries):
        rec = dwr[r][s]["dwr"][q]["recommended_axis"]
        rlab = "$K_t$" if rec == "Kt" else rec
        y_top = max(e1[i], e2[i], ekt[i])
        ax.text(xe[i], y_top + 0.35, rlab, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=OKABE_NAVY)

    ax.set_xticks(xe)
    ax.set_xticklabels([e[3] for e in entries], fontsize=8.4)
    ax.set_ylabel(r"Indicator magnitude ($\times 10^{-3}$)")
    ax.set_ylim(0.0, 15.0)
    ax.set_title(r"(b) Burgers Panel B 12-IC DWR ($P = P^{\mathrm{ref}} = 2$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.4)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_dwr_3way_audit.pdf")
    plt.close(fig)


def make_fig4_allencahn(m3: dict, s4: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    p3a = m3["part_3a_allencahn_adaptive_kt_p"]
    cfgs = ["Kt5_P1_J16", "Kt3_P2_J55", "Kt5_P2_J136"]
    clabs = [r"$K_t=5, P=1$ ($J=16$)", r"$K_t=3, P=2$ ($J=55$)", r"$K_t=5, P=2$ ($J=136$)"]
    markers = ["o", "s", "^"]
    colors = [OKABE_GREEN, OKABE_VERM, OKABE_BLUE]

    # Panel A: Work-precision Pareto frontier with slight marker offset & Pareto callout
    ax = axes[0]
    for cfg, lab, mk, col in zip(cfgs, clabs, markers, colors):
        tr = p3a["configs"][cfg]["train_s_mean"]
        qst_id = p3a["configs"][cfg]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"]
        qst_ood = p3a["configs"][cfg]["regimes"]["OOD_eps0.08_sig0.25"]["summary"]["rel_err_Q_st"]["mean"]
        ax.scatter(tr - 3.5, qst_id, s=82, marker=mk, color=col, edgecolors="black", linewidths=0.7, label=f"{lab} (Int)", zorder=4)
        ax.scatter(tr + 3.5, qst_ood, s=82, marker=mk, facecolors="none", edgecolors=col, linewidths=1.8, label=f"{lab} (Bnd)", zorder=4)
        ax.plot([tr - 3.5, tr + 3.5], [qst_id, qst_ood], color=col, linestyle=":", linewidth=1.1, zorder=3)

    # Dashed Pareto frontier line on Int
    px_par = [p3a["configs"]["Kt5_P1_J16"]["train_s_mean"] - 3.5, p3a["configs"]["Kt5_P2_J136"]["train_s_mean"] - 3.5]
    py_par = [
        p3a["configs"]["Kt5_P1_J16"]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"],
        p3a["configs"]["Kt5_P2_J136"]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"],
    ]
    ax.plot(px_par, py_par, color=OKABE_GRAY, linestyle="--", linewidth=1.0, alpha=0.7, zorder=2)
    ax.annotate(
        "Anisotropic (5,1):\n6.6$\\times$ faster, lower $Q_{\\mathrm{st}}$\nerror than (5,2)",
        xy=(40.0, 0.032), xytext=(110, 0.056),
        arrowprops=dict(arrowstyle="->", color=OKABE_GREEN, lw=1.2),
        fontsize=8.2, color=OKABE_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDF4", ec=OKABE_GREEN, lw=0.7),
    )

    ax.set_xlabel("Mean GPU training time (s)")
    ax.set_ylabel(r"Relative error in $Q_{\mathrm{st}}$")
    ax.set_xlim(15, 268)
    ax.set_ylim(0.01, 0.175)
    ax.set_title("(a) Work-precision Pareto frontier on Allen\u2013Cahn")
    ax.legend(loc="upper right", fontsize=8.0, ncol=1, frameon=True, framealpha=0.92)

    # Panel B: Matched-IC pure-temporal I_Kt comparison on Q_st (Part S4-B)
    ax = axes[1]
    ac_s4 = s4["part_s4b_allencahn_matched_ic_dwr"]["configs"]
    pairs = [
        ("ID_eps0.08_sig0.12", "Kt5_P1", "Int\n(5,1)"),
        ("ID_eps0.08_sig0.12", "Kt3_P2", "Int\n(3,2)"),
        ("ID_eps0.08_sig0.12", "Kt5_P2", "Int\n(5,2)"),
        ("OOD_eps0.08_sig0.25", "Kt5_P1", "Bnd\n(5,1)"),
        ("OOD_eps0.08_sig0.25", "Kt3_P2", "Bnd\n(3,2)"),
        ("OOD_eps0.08_sig0.25", "Kt5_P2", "Bnd\n(5,2)"),
    ]
    xp = np.arange(len(pairs))
    w = 0.34
    true_kt = [ac_s4[c][r]["Q_st"]["dQ_Kt_pure"] * 1e3 for r, c, _ in pairs]
    est_kt = [ac_s4[c][r]["Q_st"]["eta_Kt_net"] * 1e3 for r, c, _ in pairs]
    ieff = [ac_s4[c][r]["Q_st"]["I_Kt_net"] for r, c, _ in pairs]

    ax.bar(xp - w / 2, true_kt, w, color=OKABE_SKY, label=r"Pure temporal $\Delta Q_{K_t}$")
    ax.bar(xp + w / 2, est_kt, w, color=OKABE_BLUE, label=r"DWR estimate $\eta_{K_t}^{\mathrm{net}}$")
    for i in range(len(pairs)):
        ax.text(xp[i], max(est_kt[i], true_kt[i]) + 0.12, f"{ieff[i]:.2f}",
                ha="center", va="bottom", fontsize=8.3, color=OKABE_NAVY)

    ax.set_xticks(xp)
    ax.set_xticklabels([p[2] for p in pairs])
    ax.set_ylabel(r"Temporal truncation error ($\times 10^{-3}$)")
    ax.set_ylim(0.0, 3.6)
    ax.set_title(r"(b) Matched-IC $K_t$-shell effectivity $I_{K_t}$ on $Q_{\mathrm{st}}$")
    ax.legend(loc="upper left", fontsize=8.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_allencahn_work_precision.pdf")
    plt.close(fig)


def make_fig5_ouu(s4: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.9, 3.9))
    c = s4["part_s4c_fair_ouu"]
    betas = c["betas"]

    # Panel A: Surrogate relative risk error across 5-query Pareto sweep (L-BFGS-B, 5/5 interior)
    ax = axes[0]
    err_p1 = [r["rel_surr_err"] * 100.0 for r in c["methods"]["surr_P1_lbfgs"]]
    err_p2 = [r["rel_surr_err"] * 100.0 for r in c["methods"]["surr_P2_lbfgs"]]
    ax.plot(betas, err_p1, "s--", color=OKABE_ORANGE, lw=1.9, ms=6.5, label=r"Surrogate $K_t=5, P=1$ ($J=16$)")
    ax.plot(betas, err_p2, "o-", color=OKABE_BLUE, lw=1.9, ms=6.5, label=r"Surrogate $K_t=5, P=2$ ($J=136$)")
    for b, v1, v2 in zip(betas, err_p1, err_p2):
        ax.text(b, v1 + 0.35, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#9A3F00")
        ax.text(b, v2 + 0.35, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8.0, color=OKABE_NAVY)
    ax.set_xlabel(r"Risk-aversion weight $\beta_{\mathrm{risk}}$")
    ax.set_ylabel(r"Relative surrogate risk error (%)")
    ax.set_xticks(betas)
    ax.set_ylim(0.0, 9.2)
    ax.set_title("(a) Nonlinear OUU surrogate risk fidelity (5/5 interior)")
    ax.legend(loc="upper right", fontsize=8.6, frameon=True, framealpha=0.92)

    # Panel B: Executed 5-query total wall-clock runtime (L-BFGS-B vs calibrated FD-WCE)
    ax = axes[1]
    tots = c["totals_5query_s"]
    spd = c["speedups"]
    methods = [
        "Diff. OUU\n$(5,2)$\nL-BFGS-B",
        "Diff. OUU\n$(5,2)$\nAdam-150",
        "AD-WCE\n$(5,2)$\nL-BFGS-B",
        "FD-WCE\n$(5,2)$\n$\\epsilon=10^{-3}$",
        "FD-WCE\n$(7,2)$\n$\\epsilon=10^{-3}$",
    ]
    vals = [
        tots["surr_P2_lbfgs"],
        tots["surr_P2_adam"],
        tots["wce_ad_52"],
        tots["wce_fd_52_eps1e3"],
        tots["wce_fd_72_eps1e3"],
    ]
    cols = [OKABE_GREEN, OKABE_BLUE, OKABE_SKY, OKABE_ORANGE, OKABE_VERM]
    xm = np.arange(len(methods))
    bars = ax.bar(xm, vals, 0.58, color=cols, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f} s",
                ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=OKABE_NAVY)
    ax.set_xticks(xm)
    ax.set_xticklabels(methods, fontsize=7.9)
    ax.set_ylabel("Total 5-query wall-clock time (s)")
    ax.set_ylim(0.0, 86.0)
    ax.set_title("(b) Executed 5-query nonlinear OUU runtime")
    ax.text(
        0.04, 0.94,
        f"$(5,2)$ L-BFGS-B speedup:\n"
        f"{spd['P2_lbfgs_vs_ad52']:.1f}$\\times$ vs. AD-WCE $(5,2)$\n"
        f"{spd['P2_lbfgs_vs_fd52']:.1f}$\\times$ vs. FD-WCE $(5,2)$",
        transform=ax.transAxes, fontsize=8.0, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_ouu_amortization.pdf")
    plt.close(fig)


def main() -> None:
    _set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    m2 = json.loads(
        (ROOT / "results" / "kaggle_m2_download" / "results" / "kaggle_m2" / "summary_milestone2_burgers.json").read_text(encoding="utf-8")
    )
    m3 = json.loads(
        (ROOT / "results" / "kaggle_m3_download" / "project" / "results" / "kaggle_m3" / "summary_milestone3_adaptive_ouu.json").read_text(encoding="utf-8")
    )
    m4 = json.loads(
        (ROOT / "results" / "kaggle_m4_download" / "summary_milestone4_strengthening.json").read_text(encoding="utf-8")
    )
    e12 = json.loads((ROOT / "results" / "gap_audit" / "e12_dwr_3way_decomposition.json").read_text(encoding="utf-8"))
    s4 = json.loads((ROOT / "results" / "kaggle_s4_download" / "summary_s4_strengthening.json").read_text(encoding="utf-8"))

    # Remove legacy overlapping figure filenames so paper/figures/ holds exactly fig1..fig5
    for old_name in (
        "fig1_burgers_radial_contraction.pdf",
        "fig2_dwr_3way_audit.pdf",
        "fig3_allencahn_work_precision.pdf",
        "fig4_ouu_amortization.pdf",
    ):
        old_p = FIG_DIR / old_name
        if old_p.exists():
            old_p.unlink()

    make_fig2_burgers(m2, m3, m4)
    make_fig3_dwr(e12, s4)
    make_fig4_allencahn(m3, s4)
    make_fig5_ouu(s4)
    for f in sorted(FIG_DIR.glob("*.pdf")):
        print(f"{f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()
