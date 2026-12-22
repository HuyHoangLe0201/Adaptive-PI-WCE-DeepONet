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
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 9.8,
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
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=9.2)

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
                ha="center", va="bottom", fontsize=9.0, rotation=90)
    for bar, err in zip(b2, evb_ood_s):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + err + 0.012, f"{h:.3f}",
                ha="center", va="bottom", fontsize=9.0, rotation=90)

    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b)
    ax.set_ylabel(r"Relative variance error $e_{\mathrm{var}}$")
    ax.set_ylim(0.0, 0.72)
    ax.set_title(r"(b) De-confounded Panel B (3000 ep, mode-0 unweighted)")
    ax.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.92, fontsize=9.4)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_burgers_radial_contraction.pdf")
    plt.close(fig)


def make_fig3_dwr(e12: dict, s4: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.25))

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
    ax.axhline(1.0, color=OKABE_GRAY, linestyle="--", linewidth=1.1, label="Exact effectivity ($I = 1$)")
    ax.axhline(0.0, color=OKABE_GRAY, linestyle=":", linewidth=0.8)
    ax.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[3] for c in cases], fontsize=8.8)
    ax.text(1.5, -0.22, "Burgers", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.6, fontweight="bold", color=OKABE_NAVY)
    ax.text(5.5, -0.22, "Allen\u2013Cahn", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.6, fontweight="bold", color=OKABE_NAVY)
    ax.set_ylabel("DWR effectivity index")
    ax.set_ylim(-1.95, 5.05)
    ax.set_title(r"(a) Shell back-reaction correction ($I_{\mathrm{dir}}$ vs. $I_{\mathrm{fb}}$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9.4)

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
        ax.text(xe[i], y_top + 0.35, rlab, ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=OKABE_NAVY)

    ax.set_xticks(xe)
    ax.set_xticklabels([e[3] for e in entries], fontsize=10.2)
    ax.set_ylabel(r"Indicator magnitude ($\times 10^{-3}$)")
    ax.set_ylim(0.0, 17.8)
    ax.set_title(r"(b) Burgers Panel B 12-IC DWR ($P = P^{\mathrm{ref}} = 2$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9.4)

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(FIG_DIR / "fig3_dwr_3way_audit.pdf")
    plt.close(fig)


def make_fig4_allencahn(m3: dict, s6: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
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
        ax.scatter(tr - 3.5, qst_id, s=84, marker=mk, color=col, edgecolors="black", linewidths=0.7, label=f"{lab} (Int)", zorder=4)
        ax.scatter(tr + 3.5, qst_ood, s=84, marker=mk, facecolors="none", edgecolors=col, linewidths=1.8, label=f"{lab} (Bnd)", zorder=4)
        ax.plot([tr - 3.5, tr + 3.5], [qst_id, qst_ood], color=col, linestyle=":", linewidth=1.1, zorder=3)

    px_par = [p3a["configs"]["Kt5_P1_J16"]["train_s_mean"] - 3.5, p3a["configs"]["Kt5_P2_J136"]["train_s_mean"] - 3.5]
    py_par = [
        p3a["configs"]["Kt5_P1_J16"]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"],
        p3a["configs"]["Kt5_P2_J136"]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"],
    ]
    ax.plot(px_par, py_par, color=OKABE_GRAY, linestyle="--", linewidth=1.0, alpha=0.7, zorder=2)
    ax.annotate(
        "Anisotropic (5,1):\n6.6$\\times$ faster, lower $Q_{\\mathrm{st}}$\nerror than (5,2)",
        xy=(40.0, 0.032), xytext=(108, 0.056),
        arrowprops=dict(arrowstyle="->", color=OKABE_GREEN, lw=1.2),
        fontsize=9.2, color=OKABE_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDF4", ec=OKABE_GREEN, lw=0.7),
    )

    ax.set_xlabel("Mean GPU training time (s)")
    ax.set_ylabel(r"Relative error in $Q_{\mathrm{st}}$")
    ax.set_xlim(15, 268)
    ax.set_ylim(0.01, 0.185)
    ax.set_title("(a) Work-precision Pareto frontier on Allen\u2013Cahn")
    ax.legend(loc="upper right", fontsize=9.0, ncol=1, frameon=True, framealpha=0.92)

    # Panel B: Full-resolution S6-B (Nx=Nt=64, 12 ICs) I_Kt & fixed P=1 I_P effectivities on Q_st
    ax = axes[1]
    ac_s6 = s6["part_s6b_allencahn_nt64_and_live_alg1"]["audit_4b"]
    bars_spec = [
        ("Int\n(5,1)\n$I_{K_t}$", ac_s6["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["I_Kt_net"], OKABE_BLUE),
        ("Int\n(3,2)\n$I_{K_t}$", ac_s6["Int_eps0.08_sig0.15"]["Kt3_P2"]["Q_st"]["I_Kt_net"], OKABE_BLUE),
        ("Int\n(5,2)\n$I_{K_t}$", ac_s6["Int_eps0.08_sig0.15"]["Kt5_P2"]["Q_st"]["I_Kt_net"], OKABE_BLUE),
        ("Bnd\n(5,1)\n$I_{K_t}$", ac_s6["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["I_Kt_net"], OKABE_SKY),
        ("Bnd\n(3,2)\n$I_{K_t}$", ac_s6["Bnd_eps0.04_sig0.25"]["Kt3_P2"]["Q_st"]["I_Kt_net"], OKABE_SKY),
        ("Bnd\n(5,2)\n$I_{K_t}$", ac_s6["Bnd_eps0.04_sig0.25"]["Kt5_P2"]["Q_st"]["I_Kt_net"], OKABE_SKY),
        ("Int\n(5,1)\n$I_P$", ac_s6["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["I_P_net"], OKABE_GREEN),
        ("Bnd\n(5,1)\n$I_P$", ac_s6["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["I_P_net"], OKABE_VERM),
    ]
    xp = np.arange(len(bars_spec))
    vals_eff = [b[1] for b in bars_spec]
    cols_eff = [b[2] for b in bars_spec]
    ax.bar(xp, vals_eff, 0.62, color=cols_eff, edgecolor="black", linewidth=0.5, zorder=2)
    ax.axhline(1.0, color=OKABE_GRAY, linestyle="--", linewidth=1.2, label="Exact effectivity ($I = 1$)", zorder=1)
    for i, v in enumerate(vals_eff):
        ax.text(
            xp[i],
            v + 0.025,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=OKABE_NAVY,
            zorder=5,
            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.88),
        )

    ax.set_xticks(xp)
    ax.set_xticklabels([b[0] for b in bars_spec], fontsize=10.3)
    ax.set_ylabel(r"DWR effectivity index on $Q_{\mathrm{st}}$")
    ax.set_ylim(0.0, 1.32)
    ax.set_title(r"(b) $N_x=N_t=64$, $12$-IC $I_{K_t}$ & $P=1$ $I_P$ effectivity")
    ax.legend(loc="lower right", fontsize=10.3, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_allencahn_work_precision.pdf")
    plt.close(fig)


def make_fig5_ouu(s5: dict, s18: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    c = s5["part_s5c_60query_ouu"]
    betas = c["betas"]
    qs = c["queries"]

    # Panel A: 60-query mean suboptimality gap (12 targets per beta) + 2*delta_bar bound
    ax = axes[0]
    p1_m, p2_m, ws_m, bd_m = [], [], [], []
    for b in betas:
        sub = [q for q in qs if abs(q["beta"] - b) < 1e-9]
        p1_m.append(float(np.mean([q["certificate"]["subopt_P1"] for q in sub])) * 1e3)
        p2_m.append(float(np.mean([q["certificate"]["subopt_P2"] for q in sub])) * 1e3)
        ws_m.append(float(np.mean([q["certificate"]["subopt_warm_start_1step"] for q in sub])) * 1e3)
        bd_m.append(float(np.mean([q["certificate"]["two_delta_bar_bound"] for q in sub])) * 1e3)

    ax.plot(betas, bd_m, "^:", color=OKABE_GRAY, lw=1.7, ms=6.2, label=r"Prop. 3 bound $2\bar{\delta}_{2\mathrm{pt}}$ (60/60 hold)")
    ax.plot(betas, p1_m, "s--", color=OKABE_ORANGE, lw=1.9, ms=6.5, label=r"Surr. $(5,1)$ vs. AD-WCE")
    ax.plot(betas, p2_m, "o-", color=OKABE_BLUE, lw=2.0, ms=6.5, label=r"Surr. $(5,2)$ vs. AD-WCE")
    ax.plot(betas, ws_m, "d-", color=OKABE_GREEN, lw=1.7, ms=5.8, label=r"$(5,2)$ + 1-step polish")

    ax.set_xlabel(r"Risk-aversion weight $\beta_{\mathrm{risk}}$")
    ax.set_ylabel(r"Mean suboptimality gap ($\times 10^{-3}$)")
    ax.set_xticks(betas)
    ax.set_ylim(0.0, 12.2)
    ax.set_title("(a) 60-query OUU suboptimality (12 targets $\\times$ 5 $\\beta$)")
    ax.legend(loc="upper left", fontsize=9.3, frameon=True, framealpha=0.92)

    # Panel B: S18 unified single-session 3-seed d_a=3 60-query wall-clock break-even
    ax = axes[1]
    d3 = s18["part_d3"]
    m = d3["methods"]
    sup64 = m["supervised_N64"]["summary"]
    p2 = m["pi_wce_p2"]["summary"]
    ws1 = m["pi_wce_p2_polish1"]["summary"]
    ad_tot = float(d3["ad_total_s"])
    p2_off = float(p2["offline_s"]["mean"])
    p2_on = float(p2["online_s"]["mean"])
    ws1_extra = float(ws1["online_s"]["mean"]) - p2_on

    methods = [
        "Sup. $N=64$\n+ data/train",
        "PI-WCE $(5,2)$\n+ train",
        "$(5,2)$ + WS1\n+ train",
        "AD-WCE\n$(5,2)$",
    ]
    off_vals = [float(sup64["offline_s"]["mean"]), p2_off, p2_off, 0.0]
    on_vals = [float(sup64["online_s"]["mean"]), p2_on, p2_on, ad_tot]
    ws_vals = [0.0, 0.0, ws1_extra, 0.0]
    bottoms_ws = [ov + nv for ov, nv in zip(off_vals, on_vals)]
    xm = np.arange(len(methods))
    ax.bar(xm, off_vals, 0.56, color="#CBD5E1", edgecolor="black", linewidth=0.5, label="Offline data/train")
    ax.bar(xm, on_vals, 0.56, bottom=off_vals, color=[OKABE_GREEN, OKABE_GREEN, OKABE_GREEN, OKABE_ORANGE],
           edgecolor="black", linewidth=0.5, label="Online 60-query solve")
    ax.bar(xm, ws_vals, 0.56, bottom=bottoms_ws, color=OKABE_BLUE,
           edgecolor="black", linewidth=0.5, label="1-step AD-WCE polish")
    for i, (ov, nv, wv) in enumerate(zip(off_vals, on_vals, ws_vals)):
        tot_v = ov + nv + wv
        ax.text(xm[i], tot_v + 10.0, f"{tot_v:.0f} s",
                ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=OKABE_NAVY)

    ax.set_xticks(xm)
    ax.set_xticklabels(methods, fontsize=9.2)
    ax.set_ylabel("Total 60-query wall-clock time (s)")
    ax.set_ylim(0.0, 560.0)
    ax.set_title("(b) End-to-end 60-query break-even (T4 GPU)")
    be_ad = float(p2["be_ad"]["mean"])
    alg1_be_ad = float(d3["full_alg1_be_ad"]["mean"])
    speedup_ad = float(p2["speedup_ad"]["mean"])
    sup_be_ad = float(sup64["be_ad"]["mean"])
    ax.text(
        0.025, 0.725,
        f"PI-WCE BE: {be_ad:.1f} q (Alg. 1: {alg1_be_ad:.1f})\n"
        f"Online: {speedup_ad:.1f}$\\times$ vs. AD-WCE\n"
        f"Sup. $N=64$ BE: {sup_be_ad:.1f} q ($d_a=3$)",
        transform=ax.transAxes, fontsize=8.2, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
    )
    ax.legend(loc="upper left", fontsize=8.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_ouu_amortization.pdf")
    plt.close(fig)


def _load_result_json(frozen_name: str, *fallback_paths: str) -> dict:
    """Load a canonical JSON artifact from results/frozen/, falling back to local run paths."""
    candidates = [ROOT / "results" / "frozen" / frozen_name, *(ROOT / p for p in fallback_paths)]
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find {frozen_name}. Searched:\n  - {searched}")


def main() -> None:
    _set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    m2 = _load_result_json(
        "summary_milestone2_burgers.json",
        "results/kaggle_m2_download/results/kaggle_m2/summary_milestone2_burgers.json",
        "results/milestone2/summary_milestone2_burgers.json",
    )
    m3 = _load_result_json(
        "summary_milestone3_adaptive_ouu.json",
        "results/kaggle_m3_download/project/results/kaggle_m3/summary_milestone3_adaptive_ouu.json",
        "results/milestone3/summary_milestone3_adaptive_ouu.json",
    )
    m4 = _load_result_json(
        "summary_milestone4_strengthening.json",
        "results/kaggle_m4_download/summary_milestone4_strengthening.json",
        "results/milestone4/summary_milestone4_strengthening.json",
    )
    e12 = _load_result_json(
        "e12_dwr_3way_decomposition.json",
        "results/gap_audit/e12_dwr_3way_decomposition.json",
    )
    s4 = _load_result_json(
        "summary_s4_strengthening.json",
        "results/kaggle_s4_download/summary_s4_strengthening.json",
        "results/s4/summary_s4_strengthening.json",
    )
    s5 = _load_result_json(
        "summary_s5_strengthening.json",
        "results/kaggle_s5_download/results/s5_strengthening/summary_s5_strengthening.json",
        "results/s5/summary_s5_strengthening.json",
    )
    s6 = _load_result_json(
        "summary_s6_strengthening.json",
        "results/kaggle_s6_download/results/s6_strengthening/summary_s6_strengthening.json",
        "results/s6_strengthening/summary_s6_strengthening.json",
    )
    s18 = _load_result_json("summary_s18_ouu_fairness.json")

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
    make_fig4_allencahn(m3, s6)
    make_fig5_ouu(s5, s18)
    for f in sorted(FIG_DIR.glob("*.pdf")):
        print(f"{f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()
