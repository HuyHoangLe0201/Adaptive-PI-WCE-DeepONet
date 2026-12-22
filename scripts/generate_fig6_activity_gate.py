"""Generate Figure 6: compressive Peclet activity gate and diffusive interior calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _load_result_json(frozen_name: str, *fallback_paths: str) -> dict:
    """Load a canonical JSON artifact from results/frozen/, falling back to local run paths."""
    candidates = [ROOT / "results" / "frozen" / frozen_name, *(ROOT / p for p in fallback_paths)]
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find {frozen_name}. Searched:\n  - {searched}")


def make_fig6(out_pdf: Path, out_png: Path | None = None) -> None:
    s8a = _load_result_json(
        "summary_s8_activity_gate.json",
        "results/s8_activity_gate/summary_s8_activity_gate.json",
    )
    s8b = _load_result_json(
        "summary_s8_ic_peclet.json",
        "results/s8_ic_peclet/summary_s8_ic_peclet.json",
    )
    s7 = _load_result_json(
        "summary_s7_strengthening.json",
        "results/s7_strengthening/summary_s7_strengthening.json",
        "results/kaggle_s7_download/summary_s7_strengthening.json",
    )
    s6 = _load_result_json(
        "summary_s6_strengthening.json",
        "results/kaggle_s6_download/results/s6_strengthening/summary_s6_strengthening.json",
        "results/s6_strengthening/summary_s6_strengthening.json",
    )

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.55), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel (a): Compressive Peclet activity gate over t in [0, 2.0] ---
    r_int = "Int_nu0.05_sig0.10"
    r_bnd = "Bnd_nu0.02_sig0.20"

    gp_int_ic = s8b["part_s8a_burgers_1d_t2"]["gate_profiles_ic_viscous"][r_int]
    gp_bnd_ic = s8b["part_s8a_burgers_1d_t2"]["gate_profiles_ic_viscous"][r_bnd]
    gp_int_sr = s8a["part_s8a_burgers_1d_t2"]["gate_profiles_surr_seed42"][r_int]
    gp_bnd_sr = s8a["part_s8a_burgers_1d_t2"]["gate_profiles_surr_seed42"][r_bnd]

    t = np.array(gp_int_ic["t_grid"])
    g_int_ic = np.array(gp_int_ic["gate_ratio_mean"])
    g_bnd_ic = np.array(gp_bnd_ic["gate_ratio_mean"])
    g_int_sr = np.array(gp_int_sr["gate_ratio_mean"])
    g_bnd_sr = np.array(gp_bnd_sr["gate_ratio_mean"])

    c_blue = "#0072B2"
    c_sky = "#56B4E9"
    c_verm = "#D55E00"
    c_orange = "#E69F00"
    c_grey = "#7F7F7F"
    c_green = "#009E73"

    ax1.plot(t, g_bnd_ic, color=c_verm, lw=2.0, ls="-", label=r"Bnd ($\nu=0.02$): IC-anchored")
    ax1.plot(t, g_bnd_sr, color=c_orange, lw=1.7, ls="--", label=r"Bnd ($\nu=0.02$): surrogate-measured")
    ax1.plot(t, g_int_ic, color=c_blue, lw=2.0, ls="-", label=r"Int ($\nu=0.05$): IC-anchored")
    ax1.plot(t, g_int_sr, color=c_sky, lw=1.7, ls="--", label=r"Int ($\nu=0.05$): surrogate-measured")
    ax1.fill_between(t, g_bnd_sr, g_bnd_ic, color=c_orange, alpha=0.14)

    ax1.annotate(
        "Front-smoothing\nshutoff",
        xy=(0.75, 0.45),
        xytext=(0.98, 0.30),
        fontsize=7.2,
        color="#8C4B00",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#8C4B00", lw=0.9),
    )
    ax1.set_xlim(0.0, 2.0)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel(r"Physical time $t$")
    ax1.set_ylabel(r"Gate factor $c_{\mathrm{eff}}(t)\,/\,c$")
    ax1.set_title("(a) Compressive Péclet gate (1D Burgers, $T = 2.0$)", loc="left", pad=8)
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="0.85")

    # --- Panel (b): Diffusive interior calibration (1D T=2 Int & 2D T=1 Int) ---
    s6_key = "part_s6a_burgers_2d" if "part_s6a_burgers_2d" in s6 else [k for k in s6 if "2d" in k.lower()][0]
    r_2d_int = "Int_nu0.04_sig0.15"

    schemes_data = {
        "Uniform": [
            s7["part_s7b_burgers_t2"]["schemes"]["uniform"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s7["part_s7b_burgers_t2"]["schemes"]["uniform"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s6[s6_key]["schemes"]["uniform"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s6[s6_key]["schemes"]["uniform"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
        "Fixed-$c$ Signed+Eng": [
            s7["part_s7b_burgers_t2"]["schemes"]["signed_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s7["part_s7b_burgers_t2"]["schemes"]["signed_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s6[s6_key]["schemes"]["signed_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s6[s6_key]["schemes"]["signed_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
        "Surr-Gated+Eng": [
            s8a["part_s8a_burgers_1d_t2"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s8a["part_s8a_burgers_1d_t2"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s8a["part_s8b_burgers_2d"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s8a["part_s8b_burgers_2d"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
        "IC-Pe-Gated+Eng": [
            s8b["part_s8a_burgers_1d_t2"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s8b["part_s8a_burgers_1d_t2"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s8b["part_s8b_burgers_2d"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s8b["part_s8b_burgers_2d"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
    }

    labels = [
        "1D Int\n$e_{\\mathrm{var}}$",
        "1D Int\n$\\mathrm{Err}(Q_T)$",
        "2D Int\n$e_{\\mathrm{var}}$",
        "2D Int\n$\\mathrm{Err}(Q_{\\mathrm{st}})$",
    ]
    x = np.arange(len(labels))
    width = 0.195
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    colors = [c_grey, c_verm, c_sky, c_green]

    for (name, vals), off, col in zip(schemes_data.items(), offsets, colors):
        bars = ax2.bar(x + off, vals, width=width * 0.92, color=col, edgecolor="white", linewidth=0.4, label=name)
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.006,
                f"{v:.2f}".lstrip("0"),
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#222222",
                rotation=90,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Relative error (3-seed mean)")
    ax2.set_ylim(0.0, 0.385)
    ax2.set_title("(b) Diffusive interior calibration (matched WCE)", loc="left", pad=8)
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        edgecolor="0.85",
        fontsize=6.6,
        handlelength=1.2,
        columnspacing=0.8,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(w_pad=2.4)
    fig.savefig(out_pdf, bbox_inches="tight")
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}" + (f" and {out_png}" if out_png else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Fig. 6 activity-gate diagnostic PDF.")
    parser.add_argument("--out-pdf", type=str, default="paper/figures/fig6_activity_gate_t2.pdf")
    parser.add_argument("--out-png", type=str, default="")
    args = parser.parse_args()
    out_png = Path(args.out_png) if args.out_png else None
    make_fig6(Path(args.out_pdf), out_png)


if __name__ == "__main__":
    main()
