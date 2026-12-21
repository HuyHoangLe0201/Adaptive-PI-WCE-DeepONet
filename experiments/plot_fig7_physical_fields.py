"""Generate 2x4 vector figure paper/figures/fig7_physical_fields_2d.pdf from S10-B fields.

Row 1: 2D Periodic Burgers (Bnd: nu=0.02, sigma=0.20, t=T)
  (a) Mean field u_bar(x,y,T) with compressive-divergence contours (-div F'(u_bar))_+
  (b) Reference variance Var_ref(x,y,T)
  (c) Signed variance error Var_Uniform - Var_ref (diverging colorbar)
  (d) Signed variance error Var_IC-Pe+Eng - Var_ref (shared symmetric colorbar)

Row 2: 2D Periodic Allen-Cahn (Bnd: eps=0.08, sigma=0.50, t=T)
  (e) Mean phase field u_0(x,y,T)
  (f) Local closure defect D_{2,2}(x,y,T)
  (g) |Var_{C_{2,2}} - Var_{C_{2,4}}|
  (h) |Var_{C_{2,3}} - Var_{C_{2,4}}| (shared log/linear colorbar)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_fig7(npz_path: Path, pdf_out: Path, png_out: Path | None = None) -> None:
    d = np.load(npz_path)

    # Periodic Burgers 2D grid & fields
    bx, by = d["b_x"], d["b_y"]
    u_bar = d["b_u_mean_ref"]
    comp_div = d["b_comp_div"]
    v_ref = d["b_var_ref"]
    v_uni = d["b_var_uniform"]
    v_icpe = d["b_var_ic_pe_eng"]
    err_uni = v_uni - v_ref
    err_icpe = v_icpe - v_ref

    # Periodic Allen-Cahn 2D grid & fields
    ax_g, ay_g = d["a_x"], d["a_y"]
    u0_ac = d["a_u0_ref"]
    d22_xy = d["a_d22_xy"]
    ac_e22 = np.abs(d["a_var_c22"] - d["a_var_c24"])
    ac_e23 = np.abs(d["a_var_c23"] - d["a_var_c24"])

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.0,
        "axes.titlesize": 8.3,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 4, figsize=(10.6, 5.25), constrained_layout=True)
    extent_b = [0.0, 1.0, 0.0, 1.0]
    extent_a = [0.0, 1.0, 0.0, 1.0]

    # Transpose (nx, ny) -> (ny, nx) for origin='lower' with x horizontal, y vertical
    def _tr(arr: np.ndarray) -> np.ndarray:
        return arr.T

    # ---- Row 1: 2D Periodic Burgers ----
    im0 = axes[0, 0].imshow(_tr(u_bar), origin="lower", extent=extent_b, cmap="viridis", aspect="equal")
    cs_levels = np.linspace(float(comp_div.max()) * 0.35, float(comp_div.max()) * 0.85, 3)
    if float(comp_div.max()) > 1e-6:
        dx_b = 1.0 / len(bx)
        dy_b = 1.0 / len(by)
        bxx, byy = np.meshgrid((np.arange(len(bx)) + 0.5) * dx_b, (np.arange(len(by)) + 0.5) * dy_b, indexing="ij")
        axes[0, 0].contour(bxx, byy, comp_div, levels=cs_levels, colors="white", linewidths=0.85, alpha=0.92)
    axes[0, 0].set_title(r"(a) 2D Burgers $\bar{u}$ + $(-\nabla\!\cdot\!F')_+$")
    cbar0 = fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.03)
    cbar0.ax.tick_params(labelsize=6.8)

    im1 = axes[0, 1].imshow(_tr(v_ref), origin="lower", extent=extent_b, cmap="magma", aspect="equal")
    axes[0, 1].set_title(r"(b) Reference $\mathrm{Var}_{\mathrm{ref}}$")
    cbar1 = fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.03)
    cbar1.ax.tick_params(labelsize=6.8)

    vmax_b = float(max(np.abs(err_uni).max(), np.abs(err_icpe).max(), 1e-8))
    im2 = axes[0, 2].imshow(
        _tr(err_uni), origin="lower", extent=extent_b, cmap="RdBu_r", vmin=-vmax_b, vmax=vmax_b, aspect="equal"
    )
    axes[0, 2].set_title(r"(c) $\mathrm{Var}_{\mathrm{Uniform}}-\mathrm{Var}_{\mathrm{ref}}$")
    cbar2 = fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.03)
    cbar2.ax.tick_params(labelsize=6.8)

    im3 = axes[0, 3].imshow(
        _tr(err_icpe), origin="lower", extent=extent_b, cmap="RdBu_r", vmin=-vmax_b, vmax=vmax_b, aspect="equal"
    )
    axes[0, 3].set_title(r"(d) $\mathrm{Var}_{\mathrm{IC\text{-}Pe+Eng}}-\mathrm{Var}_{\mathrm{ref}}$")
    cbar3 = fig.colorbar(im3, ax=axes[0, 3], fraction=0.046, pad=0.03)
    cbar3.ax.tick_params(labelsize=6.8)

    # ---- Row 2: 2D Periodic Allen-Cahn ----
    im4 = axes[1, 0].imshow(_tr(u0_ac), origin="lower", extent=extent_a, cmap="coolwarm", aspect="equal")
    axes[1, 0].set_title(r"(e) 2D Allen–Cahn $u_{\mathbf{0}}(x,y,T)$")
    cbar4 = fig.colorbar(im4, ax=axes[1, 0], fraction=0.046, pad=0.03)
    cbar4.ax.tick_params(labelsize=6.8)

    im5 = axes[1, 1].imshow(_tr(d22_xy), origin="lower", extent=extent_a, cmap="inferno", aspect="equal")
    axes[1, 1].set_title(r"(f) Closure defect $D_{2,2}(x,y,T)$")
    cbar5 = fig.colorbar(im5, ax=axes[1, 1], fraction=0.046, pad=0.03)
    cbar5.ax.tick_params(labelsize=6.8)
    cbar5.formatter.set_powerlimits((-2, 2))
    cbar5.update_ticks()

    vmax_a = float(max(ac_e22.max(), ac_e23.max(), 1e-10))
    im6 = axes[1, 2].imshow(
        _tr(ac_e22), origin="lower", extent=extent_a, cmap="viridis", vmin=0.0, vmax=vmax_a, aspect="equal"
    )
    axes[1, 2].set_title(r"(g) $|\mathrm{Var}_{\mathcal{C}_{2,2}}-\mathrm{Var}_{\mathcal{C}_{2,4}}|$")
    cbar6 = fig.colorbar(im6, ax=axes[1, 2], fraction=0.046, pad=0.03)
    cbar6.ax.tick_params(labelsize=6.8)
    cbar6.formatter.set_powerlimits((-2, 2))
    cbar6.update_ticks()

    im7 = axes[1, 3].imshow(
        _tr(ac_e23), origin="lower", extent=extent_a, cmap="viridis", vmin=0.0, vmax=vmax_a, aspect="equal"
    )
    axes[1, 3].set_title(r"(h) $|\mathrm{Var}_{\mathcal{C}_{2,3}}-\mathrm{Var}_{\mathcal{C}_{2,4}}|$")
    cbar7 = fig.colorbar(im7, ax=axes[1, 3], fraction=0.046, pad=0.03)
    cbar7.ax.tick_params(labelsize=6.8)
    cbar7.formatter.set_powerlimits((-2, 2))
    cbar7.update_ticks()

    for r in range(2):
        for c in range(4):
            ax = axes[r, c]
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_yticks([0.0, 0.5, 1.0])
            if r == 1:
                ax.set_xlabel("$x$")
            if c == 0:
                ax.set_ylabel("$y$")
            else:
                ax.set_yticklabels([])

    pdf_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_out, format="pdf", bbox_inches="tight")
    if png_out is not None:
        png_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_out, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_out}" + (f" and {png_out}" if png_out else ""))


def _resolve_npz_path(user_path: str) -> Path:
    candidates = [
        Path(user_path),
        Path("results/frozen/fields_2d_fig7.npz"),
        Path("results/s10_strengthening/results/s10_strengthening/fields_2d_fig7.npz"),
        Path("results/s10_strengthening/fields_2d_fig7.npz"),
    ]
    for path in candidates:
        if path.exists():
            return path
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not locate fields_2d_fig7.npz. Searched:\n  - {searched}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Fig. 7 2D physical-space diagnostics.")
    parser.add_argument("--npz", type=str, default="results/frozen/fields_2d_fig7.npz")
    parser.add_argument("--pdf-out", type=str, default="paper/figures/fig7_physical_fields_2d.pdf")
    parser.add_argument("--png-out", type=str, default="")
    args = parser.parse_args()
    png_p = Path(args.png_out) if args.png_out else None
    make_fig7(_resolve_npz_path(args.npz), Path(args.pdf_out), png_p)


if __name__ == "__main__":
    main()
