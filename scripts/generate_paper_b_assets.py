"""Generate verified vector PDF figures for Paper B from frozen JSON results."""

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


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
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


def make_fig1_burgers(m2: dict, m3: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

    schemes = ["uniform", "rad", "unsigned_grad", "signed_comp", "signed_comp_energy"]
    labels = ["Uniform", "RAD", "Unsigned\nGrad", "Signed\nComp", "Signed\n+ Energy"]
    x = np.arange(len(schemes))
    w = 0.34

    # Panel A: Milestone 2 (2000 ep) Variance Error & Radial Bias (ID & OOD)
    ax = axes[0]
    ev_id = [m2["schemes"][s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["mean"] for s in schemes]
    ev_id_s = [m2["schemes"][s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["std"] for s in schemes]
    ev_ood = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["mean"] for s in schemes]
    ev_ood_s = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["std"] for s in schemes]

    bn_id = [m2["schemes"][s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["B_norm"]["mean"] for s in schemes]
    bn_ood = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["B_norm"]["mean"] for s in schemes]

    ax.bar(x - w / 2, ev_id, w, yerr=ev_id_s, capsize=3, color=OKABE_BLUE, label=r"$e_{\mathrm{var}}$ (Int)")
    ax.bar(x + w / 2, ev_ood, w, yerr=ev_ood_s, capsize=3, color=OKABE_VERM, label=r"$e_{\mathrm{var}}$ (Bnd)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x - w / 2, bn_id, "o-", color=OKABE_GREEN, linewidth=1.6, markersize=5, label=r"$B_{\mathrm{norm}}$ (Int)")
    ax2.plot(x + w / 2, bn_ood, "s--", color=OKABE_ORANGE, linewidth=1.6, markersize=5, label=r"$B_{\mathrm{norm}}$ (Bnd)")
    ax2.axhline(0.0, color=OKABE_GRAY, linewidth=0.9, linestyle=":")
    ax2.set_ylabel(r"Radial norm bias $B_{\mathrm{norm}}$")
    ax2.set_ylim(-0.26, 0.14)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"Relative variance error $e_{\mathrm{var}}$")
    ax.set_ylim(0.0, 0.80)
    ax.set_title("(a) Five-scheme Burgers ablation (2000 epochs)")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    # Panel B: Milestone 3C (3000 ep, mode-0 unweighted) comparing Uniform vs Signed Comp + Energy
    ax = axes[1]
    p3c = m3["part_3c_burgers_mode0_fix"]["schemes"]
    metrics = ["e_mean", "e_var", "rad_frac", "top20_comp_var_err_share"]
    mlabs = [r"$e_{\mathrm{mean}}$", r"$e_{\mathrm{var}}$", r"$f_{\mathrm{rad}}$", "Top-20%\nshare"]
    xm = np.arange(len(metrics))
    wb = 0.20

    u_id = [p3c["uniform"]["regimes"]["ID_nu0.04_sig0.15"]["summary"][m]["mean"] for m in metrics]
    s_id = [p3c["signed_comp_energy"]["regimes"]["ID_nu0.04_sig0.15"]["summary"][m]["mean"] for m in metrics]
    u_ood = [p3c["uniform"]["regimes"]["OOD_nu0.02_sig0.20"]["summary"][m]["mean"] for m in metrics]
    s_ood = [p3c["signed_comp_energy"]["regimes"]["OOD_nu0.02_sig0.20"]["summary"][m]["mean"] for m in metrics]

    ax.bar(xm - 1.5 * wb, u_id, wb, color=OKABE_SKY, label="Uniform (Int)")
    ax.bar(xm - 0.5 * wb, s_id, wb, color=OKABE_BLUE, label="Signed Comp + Energy (Int)")
    ax.bar(xm + 0.5 * wb, u_ood, wb, color=OKABE_ORANGE, label="Uniform (Bnd)")
    ax.bar(xm + 1.5 * wb, s_ood, wb, color=OKABE_VERM, label="Signed Comp + Energy (Bnd)")

    for i, val in enumerate(s_id):
        ax.text(xm[i] - 0.5 * wb, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, rotation=90)
    for i, val in enumerate(u_id):
        ax.text(xm[i] - 1.5 * wb, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, rotation=90)

    ax.set_xticks(xm)
    ax.set_xticklabels(mlabs)
    ax.set_ylabel("Error / fraction")
    ax.set_ylim(0.0, 0.84)
    ax.set_title(r"(b) Mode-$\mathbf{0}$-unweighted fix (3000 epochs, Int & Bnd)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_burgers_radial_contraction.pdf")
    plt.close(fig)


def make_fig2_dwr(e12: dict, m2: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1))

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
    ax.bar(xc + w / 2, i_fb, w, color=OKABE_BLUE, label=r"Net $I_{\mathrm{fb}}$ (with active back-reaction)")
    ax.axhline(1.0, color=OKABE_GRAY, linestyle="--", linewidth=1.1, label="Exact effectivity ($I = 1$)")
    ax.axhline(0.0, color=OKABE_GRAY, linestyle=":", linewidth=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[3] for c in cases], fontsize=8.4, rotation=30, ha="right")
    ax.set_ylabel("DWR effectivity index")
    ax.set_ylim(-1.9, 4.4)
    ax.set_title(r"(a) Shell back-reaction correction ($I_{\mathrm{dir}}$ vs. $I_{\mathrm{fb}}$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel B: M2 GPU DWR Budget split (NN vs Kt) on Burgers seed 42
    ax = axes[1]
    dwr = m2["dwr_audit"]
    entries = [
        ("ID_nu0.04_sig0.15", "uniform", "Q_st", "Int Unif.\n$Q_{\\mathrm{st}}$"),
        ("ID_nu0.04_sig0.15", "signed_comp_energy", "Q_st", "Int S+E\n$Q_{\\mathrm{st}}$"),
        ("ID_nu0.04_sig0.15", "uniform", "Q_loc", "Int Unif.\n$Q_{\\mathrm{loc}}$"),
        ("ID_nu0.04_sig0.15", "signed_comp_energy", "Q_loc", "Int S+E\n$Q_{\\mathrm{loc}}$"),
        ("OOD_nu0.02_sig0.20", "uniform", "Q_st", "Bnd Unif.\n$Q_{\\mathrm{st}}$"),
        ("OOD_nu0.02_sig0.20", "signed_comp_energy", "Q_st", "Bnd S+E\n$Q_{\\mathrm{st}}$"),
    ]
    xe = np.arange(len(entries))
    nn_abs = [abs(dwr[r][s][q]["eta_NN_adj"]) * 1e3 for r, s, q, _ in entries]
    kt_abs = [abs(dwr[r][s][q]["eta_Kt_net"]) * 1e3 for r, s, q, _ in entries]

    ax.bar(xe, nn_abs, 0.55, color=OKABE_VERM, label=r"$|\eta_{\mathrm{NN}}^{(1)}|$ (active NN adjoint)")
    ax.bar(xe, kt_abs, 0.55, bottom=nn_abs, color=OKABE_GREEN, label=r"$|\eta_{K_t}^{\mathrm{net}}|$ (temporal chaos shell)")
    for i, (r, s, q, _) in enumerate(entries):
        rec = dwr[r][s][q]["recommended_axis"]
        rlab = "$K_t$" if rec == "Kt" else rec
        ax.text(xe[i], nn_abs[i] + kt_abs[i] + 0.35, f"Axis: {rlab}", ha="center", va="bottom", fontsize=8.8)

    ax.set_xticks(xe)
    ax.set_xticklabels([e[3] for e in entries], fontsize=9.0)
    ax.set_ylabel(r"Estimated QoI error ($\times 10^{-3}$)")
    ax.set_ylim(0.0, 25.0)
    ax.set_title("(b) Three-way DWR refinement guidance on Burgers GPU")
    ax.legend(loc="upper left", fontsize=10.5, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_dwr_3way_audit.pdf")
    plt.close(fig)


def make_fig3_allencahn(m3: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    p3a = m3["part_3a_allencahn_adaptive_kt_p"]
    cfgs = ["Kt5_P1_J16", "Kt3_P2_J55", "Kt5_P2_J136"]
    clabs = [r"$K_t=5, P=1$ ($J=16$)", r"$K_t=3, P=2$ ($J=55$)", r"$K_t=5, P=2$ ($J=136$)"]
    markers = ["o", "s", "^"]
    colors = [OKABE_GREEN, OKABE_VERM, OKABE_BLUE]

    # Panel A: Training time vs rel_err_Q_st on ID and OOD
    ax = axes[0]
    for cfg, lab, mk, col in zip(cfgs, clabs, markers, colors):
        tr = p3a["configs"][cfg]["train_s_mean"]
        qst_id = p3a["configs"][cfg]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"]
        qst_ood = p3a["configs"][cfg]["regimes"]["OOD_eps0.08_sig0.25"]["summary"]["rel_err_Q_st"]["mean"]
        ax.scatter(tr, qst_id, s=85, marker=mk, color=col, edgecolors="black", linewidths=0.7, label=f"{lab} (Int)")
        ax.scatter(tr, qst_ood, s=85, marker=mk, facecolors="none", edgecolors=col, linewidths=1.8, label=f"{lab} (Bnd)")
        ax.plot([tr, tr], [qst_id, qst_ood], color=col, linestyle=":", linewidth=1.1)

    ax.set_xlabel("Mean GPU training time (s)")
    ax.set_ylabel(r"Relative error in $Q_{\mathrm{st}}$")
    ax.set_xlim(15, 265)
    ax.set_ylim(0.01, 0.175)
    ax.set_title("(a) Work-precision Pareto frontier on Allen\u2013Cahn")
    ax.legend(loc="upper right", fontsize=8.8, ncol=1, frameon=True, framealpha=0.9)

    # Panel B: DWR eta_Kt_net vs err_Kt_true on Q_st showing 3.4x truncation drop
    ax = axes[1]
    dwr = p3a["dwr_audit"]
    pairs = [
        ("ID_eps0.08_sig0.12", "Kt3_P2_J55", "Int\n(3,2)"),
        ("ID_eps0.08_sig0.12", "Kt5_P2_J136", "Int\n(5,2)"),
        ("OOD_eps0.08_sig0.25", "Kt3_P2_J55", "Bnd\n(3,2)"),
        ("OOD_eps0.08_sig0.25", "Kt5_P2_J136", "Bnd\n(5,2)"),
    ]
    xp = np.arange(len(pairs))
    w = 0.34
    true_kt = [dwr[r][c]["Q_st"]["err_Kt_true"] * 1e3 for r, c, _ in pairs]
    est_kt = [dwr[r][c]["Q_st"]["eta_Kt_net"] * 1e3 for r, c, _ in pairs]
    ieff = [dwr[r][c]["Q_st"]["I_eff_Kt"] for r, c, _ in pairs]

    ax.bar(xp - w / 2, true_kt, w, color=OKABE_SKY, label=r"True shell error $\Delta Q_{K_t}$")
    ax.bar(xp + w / 2, est_kt, w, color=OKABE_BLUE, label=r"DWR estimate $\eta_{K_t}^{\mathrm{net}}$")
    for i, val in enumerate(est_kt):
        ax.text(xp[i], max(val, true_kt[i]) + 0.14, f"$I_{{K_t}}$={ieff[i]:.3f}", ha="center", va="bottom", fontsize=10.5)

    ax.set_xticks(xp)
    ax.set_xticklabels([p[2] for p in pairs])
    ax.set_ylabel(r"Temporal truncation error ($\times 10^{-3}$)")
    ax.set_ylim(0.0, 5.7)
    ax.set_title(r"(b) Anisotropic DWR $K_t$-shell prediction on $Q_{\mathrm{st}}$")
    ax.legend(loc="upper left", fontsize=10.5, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_allencahn_work_precision.pdf")
    plt.close(fig)


def make_fig4_ouu(m3: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    p3b = m3["part_3b_risk_averse_ouu"]
    init_t = p3b["init_truth"]
    surrs = ["Kt5_P1_J16", "Kt3_P2_J55", "Kt5_P2_J136"]
    slabs = ["Init\n(Truth)", "$K_t=5, P=1$\n($J=16$)", "$K_t=3, P=2$\n($J=55$)", "$K_t=5, P=2$\n($J=136$)"]

    # Panel A: Initial vs Optimized Mean, SD, and Risk (MC-verified & WCE-verified)
    ax = axes[0]
    x = np.arange(4)
    w = 0.25
    wce_means = [init_t["wce_mean"]] + [p3b["surrogates"][s]["opt_truth"]["wce_mean"] for s in surrs]
    wce_sds = [init_t["wce_sd"]] + [p3b["surrogates"][s]["opt_truth"]["wce_sd"] for s in surrs]
    wce_risks = [init_t["wce_risk"]] + [p3b["surrogates"][s]["opt_truth"]["wce_risk"] for s in surrs]
    mc_risks = [init_t["mc_risk"]] + [p3b["surrogates"][s]["opt_truth"]["mc_risk"] for s in surrs]

    ax.bar(x - w, wce_means, w, color=OKABE_BLUE, label=r"$\mathbb{E}[Q_f]$ (WCE ref)")
    ax.bar(x, wce_sds, w, color=OKABE_ORANGE, label=r"$\mathrm{SD}[Q_f]$ (WCE ref)")
    ax.bar(x + w, wce_risks, w, color=OKABE_GREEN, label=r"$\mathcal{R}_{\mathrm{risk}}$ (WCE ref, $\beta_{\mathrm{risk}}=1$)")
    ax.plot(x + w, mc_risks, "ko", markersize=5, label=r"$\mathcal{R}_{\mathrm{risk}}$ (MC-500, $\beta_{\mathrm{risk}}=1$)")
    ax.axhline(0.0, color=OKABE_GRAY, linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(slabs)
    ax.set_ylabel("Objective value")
    ax.set_ylim(-0.32, 0.20)
    ax.set_title("(a) Risk-averse OUU objective & moments")
    ax.legend(loc="upper right", fontsize=8.6, frameon=True, framealpha=0.9)

    # Panel B: Wall-clock runtime comparison (Log scale)
    ax = axes[1]
    xs = np.arange(len(surrs))
    wb = 0.26
    t_ouu = [p3b["surrogates"][s]["ouu_wall_s"] for s in surrs]
    t_mc = [p3b["surrogates"][s]["proj_mc_fd_s"] for s in surrs]
    t_wce = [p3b["surrogates"][s]["proj_classical_wce_fd_s"] for s in surrs]

    ax.bar(xs - wb, t_ouu, wb, color=OKABE_GREEN, label="Diff. PI-WCE OUU (actual)")
    ax.bar(xs, t_mc, wb, color=OKABE_SKY, label="MC-500 FD (projected 600 evals)")
    ax.bar(xs + wb, t_wce, wb, color=OKABE_VERM, label="Classical WCE FD (projected 600 evals)")
    ax.set_yscale("log")
    for i, s in enumerate(surrs):
        sp_w = p3b["surrogates"][s]["speedup_vs_wce_fd"]
        sp_m = p3b["surrogates"][s]["speedup_vs_mc_fd"]
        ax.text(xs[i] - wb, t_ouu[i] * 1.18, f"{t_ouu[i]:.2f}s", ha="center", va="bottom", fontsize=8.8)
        ax.text(xs[i] + wb, t_wce[i] * 1.12, f"{sp_w:.0f}x", ha="center", va="bottom", fontsize=8.6, color=OKABE_VERM)
        ax.text(xs[i], t_mc[i] * 1.12, f"{sp_m:.0f}x", ha="center", va="bottom", fontsize=8.6, color=OKABE_BLUE)

    ax.set_xticks(xs)
    ax.set_xticklabels([r"$K_t=5, P=1$", r"$K_t=3, P=2$", r"$K_t=5, P=2$"])
    ax.set_ylabel("Wall-clock time (s, log scale)")
    ax.set_ylim(0.8, 1300.0)
    ax.set_title("(b) Online 150-step OUU runtime & speedup")
    ax.legend(loc="upper left", fontsize=8.6, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_ouu_amortization.pdf")
    plt.close(fig)


def main() -> None:
    _set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    m2 = json.loads(
        (ROOT / "results" / "kaggle_m2_download" / "results" / "kaggle_m2" / "summary_milestone2_burgers.json").read_text(
            encoding="utf-8"
        )
    )
    m3 = json.loads(
        (ROOT / "results" / "kaggle_m3_download" / "project" / "results" / "kaggle_m3" / "summary_milestone3_adaptive_ouu.json").read_text(
            encoding="utf-8"
        )
    )
    e12 = json.loads((ROOT / "results" / "gap_audit" / "e12_dwr_3way_decomposition.json").read_text(encoding="utf-8"))

    make_fig1_burgers(m2, m3)
    make_fig2_dwr(e12, m2)
    make_fig3_allencahn(m3)
    make_fig4_ouu(m3)
    for f in sorted(FIG_DIR.glob("*.pdf")):
        print(f"{f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()
