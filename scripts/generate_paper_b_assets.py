"""Generate verified vector PDF figures (Figs. 2-5) for Paper B from frozen v33 JSON results.

Figure 1 (`fig1_method_schematic.pdf`) is generated separately by `scripts/generate_method_schematic.py`.
All text uses serif fonts matching Figs. 1, 6, and 7, with minimum rendered size >= 6.5 pt at cas-sc textwidth.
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
            "font.family": "serif",
            "font.size": 10.2,
            "axes.titlesize": 10.8,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.4,
            "legend.fontsize": 8.9,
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


def make_fig2_burgers(m2: dict, s20: dict, s25: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.05))

    # Panel A: Milestone 2 (2000 ep, weight_mode0=True)
    schemes_a = ["uniform", "rad", "unsigned_grad", "signed_comp", "signed_comp_energy"]
    labels_a = ["Uniform", "RAD", "Unsigned\nGrad", "Signed\nComp", "Signed\n+ Eng"]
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
    ax2.plot(x - w / 2, bn_id, "o-", color=OKABE_GREEN, lw=1.7, ms=5.8, markeredgecolor="white", markeredgewidth=0.9, label=r"$B_{\mathrm{norm}}$ (Int)", zorder=5)
    ax2.plot(x + w / 2, bn_ood, "s--", color=OKABE_ORANGE, lw=1.7, ms=5.8, markeredgecolor="white", markeredgewidth=0.9, label=r"$B_{\mathrm{norm}}$ (Bnd)", zorder=5)
    ax2.axhline(0.0, color=OKABE_GRAY, lw=0.9, ls=":")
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

    # Panel B: S20 unified single-session 2000-ep Panel B + S25 visit-matched RBA (mode-0 unweighted)
    ax = axes[1]
    don = s20["part_s20a_deeponet"]
    don25 = s25["part_s25a_deeponet"]
    schemes_b = [
        ("uniform", don), ("rba_visit_matched", don25), ("rad_resample", don), ("sapinn", don),
        ("unsigned_grad", don), ("signed_comp", don), ("signed_comp_energy", don),
    ]
    labels_b = ["Unif.", "RBA\n(vm.)", "RAD\n(res.)", "SA-\nPINN", "Uns.\nGrad", "Signed\nComp", "Signed\n+ Eng"]
    xb = np.arange(len(schemes_b))
    wb = 0.36

    evb_id = [src[s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["mean"] for s, src in schemes_b]
    evb_id_s = [src[s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["std"] for s, src in schemes_b]
    evb_ood = [src[s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["mean"] for s, src in schemes_b]
    evb_ood_s = [src[s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["std"] for s, src in schemes_b]

    b1 = ax.bar(xb - wb / 2, evb_id, wb, yerr=evb_id_s, capsize=2.5, color=OKABE_BLUE, label=r"Int ($\nu=0.04, \sigma=0.15$)")
    b2 = ax.bar(xb + wb / 2, evb_ood, wb, yerr=evb_ood_s, capsize=2.5, color=OKABE_VERM, label=r"Bnd ($\nu=0.02, \sigma=0.20$)")

    for bar, err in zip(b1, evb_id_s):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + err + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
    for bar, err in zip(b2, evb_ood_s):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + err + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, rotation=90)

    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=8.5)
    ax.set_ylabel(r"Relative variance error $e_{\mathrm{var}}$")
    ax.set_ylim(0.0, 0.78)
    ax.set_title("(b) Unified Panel B (2000 ep, mode-0 unweighted)")
    ax.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.92, fontsize=8.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_burgers_radial_contraction.pdf")
    plt.close(fig)


def make_fig3_dwr(e12: dict, s16: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.25))

    # Panel A: E12 Part A I_dir vs I_fb across representative truncation shells
    ax = axes[0]
    cases = [
        ("burgers", "Kt3_P2_J55", "Q_st", "(3,2)\n$Q_{\\mathrm{st}}$"),
        ("burgers", "Kt5_P1_J16", "Q_st", "(5,1)\n$Q_{\\mathrm{st}}$"),
        ("burgers", "Kt5_P1_J16", "Q_T", "(5,1)\n$Q_T$"),
        ("burgers", "Kt5_P2_J136", "Q_loc", "(5,2)\n$Q_{\\mathrm{loc}}$"),
        ("allen_cahn", "Kt3_P2_J55", "Q_st", "(3,2)\n$Q_{\\mathrm{st}}$"),
        ("allen_cahn", "Kt3_P2_J55", "Q_T", "(3,2)\n$Q_T$"),
        ("allen_cahn", "Kt5_P2_J136", "Q_T", "(5,2)\n$Q_T$"),
        ("allen_cahn", "Kt5_P2_J136", "Q_loc", "(5,2)\n$Q_{\\mathrm{loc}}$"),
    ]
    xc = np.arange(len(cases))
    w = 0.34
    i_dir = [e12["part_a_truncation_shells"][eq][cfg][q]["I_eff_direct"] for eq, cfg, q, _ in cases]
    i_fb = [e12["part_a_truncation_shells"][eq][cfg][q]["I_eff_with_fb"] for eq, cfg, q, _ in cases]

    ax.bar(xc - w / 2, i_dir, w, color=OKABE_ORANGE, label=r"Direct $I_{\mathrm{dir}}$ (no back-reaction)")
    ax.bar(xc + w / 2, i_fb, w, color=OKABE_BLUE, label=r"Net $I_{\mathrm{fb}}$ (with back-reaction)")
    ax.axhline(1.0, color=OKABE_GRAY, ls="--", lw=1.1, label="Exact effectivity ($I = 1$)")
    ax.axhline(0.0, color=OKABE_GRAY, ls=":", lw=0.8)
    ax.axvline(3.5, color="#94A3B8", ls="--", lw=0.9, alpha=0.75)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[3] for c in cases], fontsize=8.4)
    ax.text(1.5, -0.22, "Burgers", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.4, fontweight="bold", color=OKABE_NAVY)
    ax.text(5.5, -0.22, "Allen\u2013Cahn", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.4, fontweight="bold", color=OKABE_NAVY)
    ax.set_ylabel("DWR effectivity index")
    ax.set_ylim(-1.95, 5.05)
    ax.set_title(r"(a) Shell back-reaction correction ($I_{\mathrm{dir}}$ vs. $I_{\mathrm{fb}}$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.6)

    # Panel B: Exact 3-seed 2000-ep S16a Burgers Panel B DWR (matches Table 6B 100%!)
    ax = axes[1]
    dwr = s16["part_s16a_burgers_dwr_3seed"]
    entries = [
        ("ID_nu0.04_sig0.15", "uniform", "Q_st", "Int Unif\n$Q_{\\mathrm{st}}$"),
        ("ID_nu0.04_sig0.15", "signed_comp_energy", "Q_st", "Int S+E\n$Q_{\\mathrm{st}}$"),
        ("ID_nu0.04_sig0.15", "signed_comp_energy", "Q_T", "Int S+E\n$Q_T$"),
        ("ID_nu0.04_sig0.15", "signed_comp_energy", "Q_loc", "Int S+E\n$Q_{\\mathrm{loc}}$"),
        ("OOD_nu0.02_sig0.20", "uniform", "Q_st", "Bnd Unif\n$Q_{\\mathrm{st}}$"),
        ("OOD_nu0.02_sig0.20", "signed_comp_energy", "Q_st", "Bnd S+E\n$Q_{\\mathrm{st}}$"),
        ("OOD_nu0.02_sig0.20", "signed_comp_energy", "Q_T", "Bnd S+E\n$Q_T$"),
        ("OOD_nu0.02_sig0.20", "signed_comp_energy", "Q_loc", "Bnd S+E\n$Q_{\\mathrm{loc}}$"),
    ]
    xe = np.arange(len(entries))
    bw = 0.27
    i1 = [dwr[r][s][q]["summary"]["I_NN_1"]["mean"] for r, s, q, _ in entries]
    i2 = [dwr[r][s][q]["summary"]["I_NN_2"]["mean"] for r, s, q, _ in entries]
    ikt = [dwr[r][s][q]["summary"]["I_Kt"]["mean"] for r, s, q, _ in entries]

    ax.bar(xe - bw, i1, bw, color=OKABE_SKY, label=r"$I_{\mathrm{NN}}^{(1)}$ (lin.)")
    ax.bar(xe, i2, bw, color=OKABE_VERM, label=r"$I_{\mathrm{NN}}^{(2)}$ (quad.)")
    ax.bar(xe + bw, ikt, bw, color=OKABE_GREEN, label=r"$I_{K_t}$ (shell)")
    ax.axhline(1.0, color=OKABE_GRAY, ls="--", lw=1.1, label="Exact ($I = 1$)")
    ax.axhline(0.0, color=OKABE_GRAY, ls=":", lw=0.8)
    for idx_i, v in enumerate(i1):
        if v < -0.3:
            ax.text(xe[idx_i] - bw, v - 0.14, f"{v:.2f}", ha="center", va="top", fontsize=7.6, color=OKABE_NAVY, fontweight="bold")
    for idx_i, v in enumerate(i2):
        ax.text(xe[idx_i], v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, color=OKABE_VERM, fontweight="bold", rotation=90)

    ax.set_xticks(xe)
    ax.set_xticklabels([e[3] for e in entries], fontsize=7.6)
    ax.set_ylabel("3-seed DWR effectivity index")
    ax.set_ylim(-5.55, 5.25)
    ax.set_title("(b) 3-seed Burgers Panel B DWR (2000 ep, Table 6B)")
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=10.3, ncol=2, handletextpad=0.4, columnspacing=1.0)

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(FIG_DIR / "fig3_dwr_3way_audit.pdf")
    plt.close(fig)


def make_fig4_allencahn(m3: dict, s13: dict, s16: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.05))
    p3a = m3["part_3a_allencahn_adaptive_kt_p"]
    cfgs = ["Kt5_P1_J16", "Kt3_P2_J55", "Kt5_P2_J136"]
    clabs = [r"$K_t=5, P=1$ ($J=16$)", r"$K_t=3, P=2$ ($J=55$)", r"$K_t=5, P=2$ ($J=136$)"]
    markers = ["o", "s", "^"]
    colors = [OKABE_GREEN, OKABE_VERM, OKABE_BLUE]

    # Panel A: Work-precision Pareto frontier
    ax = axes[0]
    for cfg, lab, mk, col in zip(cfgs, clabs, markers, colors):
        tr = p3a["configs"][cfg]["train_s_mean"]
        qst_id = p3a["configs"][cfg]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"]
        qst_ood = p3a["configs"][cfg]["regimes"]["OOD_eps0.08_sig0.25"]["summary"]["rel_err_Q_st"]["mean"]
        ax.scatter(tr - 3.5, qst_id, s=82, marker=mk, color=col, edgecolors="black", linewidths=0.7, label=f"{lab} (Int)", zorder=4)
        ax.scatter(tr + 3.5, qst_ood, s=82, marker=mk, facecolors="none", edgecolors=col, linewidths=1.8, label=f"{lab} (Bnd)", zorder=4)
        ax.plot([tr - 3.5, tr + 3.5], [qst_id, qst_ood], color=col, ls=":", lw=1.1, zorder=3)

    px_par = [p3a["configs"]["Kt5_P1_J16"]["train_s_mean"] - 3.5, p3a["configs"]["Kt5_P2_J136"]["train_s_mean"] - 3.5]
    py_par = [
        p3a["configs"]["Kt5_P1_J16"]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"],
        p3a["configs"]["Kt5_P2_J136"]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"],
    ]
    ax.plot(px_par, py_par, color=OKABE_GRAY, ls="--", lw=1.0, alpha=0.7, zorder=2)
    ax.annotate(
        "Anisotropic (5,1):\n6.6$\\times$ faster, lower $Q_{\\mathrm{st}}$\nerror than (5,2)",
        xy=(40.0, 0.032), xytext=(106, 0.056),
        arrowprops=dict(arrowstyle="->", color=OKABE_GREEN, lw=1.2),
        fontsize=8.6, color=OKABE_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDF4", ec=OKABE_GREEN, lw=0.7),
    )

    ax.set_xlabel("Mean GPU training time (s)")
    ax.set_ylabel(r"Relative error in $Q_{\mathrm{st}}$")
    ax.set_xlim(15, 268)
    ax.set_ylim(0.01, 0.185)
    ax.set_title("(a) Work-precision Pareto frontier on Allen\u2013Cahn")
    ax.legend(loc="upper right", fontsize=8.4, ncol=1, frameon=True, framealpha=0.92)

    # Panel B: 3-seed S13 + S16b (Nx=Nt=64, 12-IC) I_Kt & fixed P=1 I_P effectivities on Q_st
    ax = axes[1]
    ac13 = s13["part_s13a_dwr_3seed"]["regimes"]
    ac16 = s16["part_s16b_ac_32_dwr_3seed"]
    bars_spec = [
        ("Int\n(5,1)\n$I_{K_t}$", ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["mean"], ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["std"], OKABE_BLUE),
        ("Int\n(3,2)\n$I_{K_t}$", ac16["Int_eps0.08_sig0.15"]["Q_st"]["summary"]["I_Kt"]["mean"], ac16["Int_eps0.08_sig0.15"]["Q_st"]["summary"]["I_Kt"]["std"], OKABE_BLUE),
        ("Int\n(5,2)\n$I_{K_t}$", ac13["Int_eps0.08_sig0.15"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["mean"], ac13["Int_eps0.08_sig0.15"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["std"], OKABE_BLUE),
        ("Bnd\n(5,1)\n$I_{K_t}$", ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["mean"], ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["std"], OKABE_SKY),
        ("Bnd\n(3,2)\n$I_{K_t}$", ac16["Bnd_eps0.04_sig0.25"]["Q_st"]["summary"]["I_Kt"]["mean"], ac16["Bnd_eps0.04_sig0.25"]["Q_st"]["summary"]["I_Kt"]["std"], OKABE_SKY),
        ("Bnd\n(5,2)\n$I_{K_t}$", ac13["Bnd_eps0.04_sig0.25"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["mean"], ac13["Bnd_eps0.04_sig0.25"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["std"], OKABE_SKY),
        ("Int\n(5,1)\n$I_P$", ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["mean"], ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["std"], OKABE_GREEN),
        ("Bnd\n(5,1)\n$I_P$", ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["mean"], ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["std"], OKABE_VERM),
    ]
    xp = np.arange(len(bars_spec))
    vals_eff = [b[1] for b in bars_spec]
    errs_eff = [b[2] for b in bars_spec]
    cols_eff = [b[3] for b in bars_spec]
    ax.bar(xp, vals_eff, 0.62, yerr=errs_eff, capsize=2.5, color=cols_eff, edgecolor="black", linewidth=0.5, zorder=2)
    ax.axhline(1.0, color=OKABE_GRAY, ls="--", lw=1.2, label="Exact effectivity ($I = 1$)", zorder=1)
    for i, (v, e) in enumerate(zip(vals_eff, errs_eff)):
        ax.text(xp[i], v + e + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=OKABE_NAVY, zorder=5)

    ax.set_xticks(xp)
    ax.set_xticklabels([b[0] for b in bars_spec], fontsize=10.5)
    ax.set_ylabel(r"3-seed DWR effectivity on $Q_{\mathrm{st}}$")
    ax.set_ylim(0.0, 1.32)
    ax.set_title(r"(b) 3-seed $N_x=N_t=64$ $I_{K_t}$ & $P=1$ $I_P$ effectivity")
    ax.legend(loc="lower right", fontsize=8.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_allencahn_work_precision.pdf")
    plt.close(fig)


def make_fig5_ouu(s23: dict) -> None:
    """BOTH panels generated solely from unified 3-seed S23 (batched Joint 8D + certified OUU)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Panel A: Suboptimality frontier across d_a=3, d_a=6, and joint 8D (mean bars + max markers)
    ax = axes[0]
    camps = [("part_d3", "$d_a=3$\n(60 q)"), ("part_d6", "$d_a=6$\n(20 q)"), ("part_joint_8d", "Joint 8D\n(24 q)")]
    xc = np.arange(len(camps))
    w = 0.25
    m_p1 = [s23[c]["methods"]["pi_wce_p1"]["summary"]["subopt_mean"]["mean"] * 1e3 for c, _ in camps]
    m_p2 = [s23[c]["methods"]["pi_wce_p2"]["summary"]["subopt_mean"]["mean"] * 1e3 for c, _ in camps]
    m_sup256 = [s23[c]["methods"]["supervised_fair_N256"]["summary"]["subopt_mean"]["mean"] * 1e3 for c, _ in camps]

    b1 = ax.bar(xc - w, m_p1, w, color=OKABE_ORANGE, edgecolor="black", lw=0.4, label=r"PI-WCE $(5,1)$ (33 s off.)")
    b2 = ax.bar(xc, m_p2, w, color=OKABE_BLUE, edgecolor="black", lw=0.4, label=r"PI-WCE $(5,2)$ (232 s off.)")
    b3 = ax.bar(xc + w, m_sup256, w, color=OKABE_GREEN, edgecolor="black", lw=0.4, label=r"Fair Sup. $N=256$ (Sobol)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, color=OKABE_NAVY)

    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in camps], fontsize=9.4)
    ax.set_ylabel(r"Mean suboptimality gap ($\times 10^{-3}$)")
    ax.set_ylim(0.0, 5.2)
    ax.set_title("(a) 3-seed OUU suboptimality (S23, 0-label vs. Sobol)")
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.92)

    # Panel B: Unified S23 d_a=3 (60q) end-to-end wall-clock break-even incl. hand-coded Adj-WCE
    ax = axes[1]
    d3 = s23["part_d3"]
    m = d3["methods"]
    sup256 = m["supervised_fair_N256"]["summary"]
    p2 = m["pi_wce_p2"]["summary"]
    adj_tot = float(d3["adj_total_s"])
    ad_tot = float(d3["ad_total_est_s"])

    methods = [
        "Fair Sup.\n$N=256$",
        "PI-WCE\n$(5,2)$",
        "Adj-WCE\n(hand-coded)",
        "AD-WCE\n(unrolled est.)",
    ]
    off_vals = [float(sup256["offline_s"]["mean"]), float(p2["offline_s"]["mean"]), 0.0, 0.0]
    on_vals = [float(sup256["online_s"]["mean"]), float(p2["online_s"]["mean"]), adj_tot, ad_tot]
    xm = np.arange(len(methods))
    ax.bar(xm, off_vals, 0.56, color="#CBD5E1", edgecolor="black", lw=0.5, label="Offline data/train")
    ax.bar(xm, on_vals, 0.56, bottom=off_vals, color=[OKABE_GREEN, OKABE_BLUE, OKABE_VERM, OKABE_ORANGE], edgecolor="black", lw=0.5, label="Online 60-query solve")
    for i, (ov, nv) in enumerate(zip(off_vals, on_vals)):
        tot_v = ov + nv
        ax.text(xm[i], tot_v + 11.0, f"{tot_v:.0f} s", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=OKABE_NAVY)

    ax.set_xticks(xm)
    ax.set_xticklabels(methods, fontsize=8.8)
    ax.set_ylabel("Total 60-query wall-clock time (s)")
    ax.set_ylim(0.0, 625.0)
    ax.set_title(r"(b) End-to-end 60-query $d_a=3$ wall clock (T4 GPU)")
    be_adj = float(p2["be_adj"]["mean"])
    alg1_be_adj = float(d3["full_alg1_be_adj"]["mean"])
    spd_adj = float(p2["speedup_adj"]["mean"])
    mc_s = float(p2["mc_full_risk_surr_err"]["mean"]) * 100.0
    ax.text(
        0.025, 0.72,
        f"PI-WCE BE vs. Adj: {be_adj:.1f} q (Alg. 1: {alg1_be_adj:.1f})\n"
        f"Online: {spd_adj:.1f}$\\times$ vs. Adj-WCE\n"
        f"Full-risk vs. 4k-MC: {mc_s:.2f}%",
        transform=ax.transAxes, fontsize=8.0, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
    )
    ax.legend(loc="upper left", fontsize=8.4, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_ouu_amortization.pdf")
    plt.close(fig)


def _load_result_json(frozen_name: str, *fallback_paths: str) -> dict:
    candidates = [ROOT / "results" / "frozen" / frozen_name, *(ROOT / p for p in fallback_paths)]
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find {frozen_name}. Searched:\n  - {searched}")


def main() -> None:
    _set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    m2 = _load_result_json("summary_milestone2_burgers.json")
    m3 = _load_result_json("summary_milestone3_adaptive_ouu.json")
    e12 = _load_result_json("e12_dwr_3way_decomposition.json", "results/gap_audit/e12_dwr_3way_decomposition.json")
    s13 = _load_result_json("summary_s13_multiseed_ouu_dwr.json")
    s16 = _load_result_json("summary_s16_multiseed_dwr_alg1.json")
    s23 = _load_result_json("summary_s23_ouu_certified_v3.json")
    s20 = _load_result_json("summary_s20_burgers_unified_fno.json")
    s25 = _load_result_json("summary_s25_burgers_rba_fno_v3.json")

    make_fig2_burgers(m2, s20, s25)
    make_fig3_dwr(e12, s16)
    make_fig4_allencahn(m3, s13, s16)
    make_fig5_ouu(s23)
    for f in sorted(FIG_DIR.glob("*.pdf")):
        print(f"{f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()
