"""Generate Figure 1: Two-panel conceptual schematic for Paper B (JCP standard).

Panel (a): Mode-0-unweighted signed compressive calibration (Proposition 1).
Panel (b): Three-way hybrid DWR index-set partition with back-reaction and
           second-order active tangent monitor eta_NN^(2) (Theorem 1).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "paper" / "figures" / "fig1_method_schematic.pdf"
OUT_PNG = ROOT / "paper" / "figures" / "fig1_method_schematic_preview.png"

# Okabe-Ito colorblind-safe palette
C_NAVY = "#003F5C"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_ORANGE = "#D55E00"
C_AMBER = "#E69F00"
C_TEAL = "#009E73"
C_GRAY = "#D0D7DE"
C_DARK = "#1F2937"
C_LIGHT_BG = "#F6F8FA"


def _arrow(ax, xy0, xy1, color, lw=1.1, rad=0.0, mut=9.0, zorder=5):
    arr = FancyArrowPatch(
        xy0, xy1,
        arrowstyle="-|>",
        mutation_scale=mut,
        color=color,
        lw=lw,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_panel_a(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.03, 0.96, "(a) Mode-0-unweighted compressive calibration",
        fontsize=12.6, fontweight="bold", color=C_DARK, va="top", ha="left",
    )

    x = np.linspace(0.0, 1.0, 300)
    u_prof = 0.42 + 0.24 * np.sin(2.0 * np.pi * (x - 0.10)) - 0.14 * np.tanh(11.0 * (x - 0.50))
    bx0, bx1, by0, by1 = 0.05, 0.96, 0.44, 0.85
    px = bx0 + x * (bx1 - bx0)
    # Leave generous headroom above the curve for labels
    u_min, u_max = u_prof.min() - 0.10, u_prof.max() + 0.44
    py = by0 + (u_prof - u_min) / (u_max - u_min) * (by1 - by0)

    ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.75, zorder=1))

    # Shaded bands
    r_x0, r_x1 = bx0 + 0.04 * (bx1 - bx0), bx0 + 0.34 * (bx1 - bx0)
    c_x0, c_x1 = bx0 + 0.38 * (bx1 - bx0), bx0 + 0.65 * (bx1 - bx0)
    ax.add_patch(Rectangle((r_x0, by0), r_x1 - r_x0, by1 - by0, facecolor=C_TEAL, alpha=0.13, lw=0, zorder=2))
    ax.add_patch(Rectangle((c_x0, by0), c_x1 - c_x0, by1 - by0, facecolor=C_ORANGE, alpha=0.14, lw=0, zorder=2))

    # Curve
    ax.plot(px, py, color=C_NAVY, lw=1.9, zorder=4)

    # Non-overlapping labels cleanly ABOVE the curve
    ax.text(
        (r_x0 + r_x1) / 2, by1 - 0.025,
        "Rarefaction\n$\\nabla\\!\\cdot\\!\\mathbf{F}'(\\bar{u}) > 0$\n(damping)",
        fontsize=10.6, color="#005F45", ha="center", va="top", linespacing=1.15, zorder=5,
    )
    ax.text(
        (c_x0 + c_x1) / 2, by1 - 0.025,
        "Compressive\n$(-\\nabla\\!\\cdot\\!\\mathbf{F}'(\\bar{u}))_+$\n(energy pump)",
        fontsize=10.6, color="#9A3F00", ha="center", va="top", linespacing=1.15, zorder=5,
    )
    ax.text(
        bx0 + 0.81 * (bx1 - bx0), by0 + 0.28,
        "Base flow $\\hat{u}_{\\mathbf{0}}$\n($\\mathbb{T}_L^d$ or $\\mathcal{D}$)",
        fontsize=10.6, color=C_NAVY, ha="center", va="center", linespacing=1.16, zorder=5,
    )

    ax.text(0.415, by0 - 0.025, "Spatial coordinate $x$", fontsize=10.5, color="#475569", ha="center", va="top")

    # Bottom decoupled boxes
    box_y, box_h = 0.055, 0.245
    ax.add_patch(FancyBboxPatch((0.05, box_y), 0.41, box_h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor="#EEF5F9", edgecolor=C_BLUE, lw=1.15, zorder=2))
    ax.add_patch(FancyBboxPatch((0.53, box_y), 0.43, box_h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor="#FFF4EB", edgecolor=C_ORANGE, lw=1.15, zorder=2))

    ax.text(0.255, box_y + box_h - 0.022, "Mean mode ($|\\alpha| = 0$)",
            fontsize=11.0, fontweight="bold", color=C_NAVY, ha="center", va="top")
    ax.text(0.255, box_y + 0.095, "Unit weight ($w = 1$)\nMass lift (per. Burgers)\nPreserves $e_{\\mathrm{mean}}$",
            fontsize=10.3, color=C_DARK, ha="center", va="center", linespacing=1.22)

    ax.text(0.745, box_y + box_h - 0.022, "Stochastic modes ($|\\alpha| \\geq 1$)",
            fontsize=11.0, fontweight="bold", color="#9A3F00", ha="center", va="top")
    ax.text(0.745, box_y + 0.095, "Signed $w_{\\mathrm{comp}}$ on front\n$\\mathcal{L}_{\\mathrm{eng}}$ overshoot guard\nCuts radial bias $B_{\\mathrm{norm}}$",
            fontsize=10.4, color=C_DARK, ha="center", va="center", linespacing=1.22)

    # Clean slim arrows (zero text collision)
    _arrow(ax, (0.21, by0 - 0.01), (0.21, box_y + box_h + 0.015), C_BLUE, lw=1.25, mut=11.0)
    _arrow(ax, (0.56, by0 - 0.01), (0.72, box_y + box_h + 0.015), C_ORANGE, lw=1.35, rad=-0.10, mut=11.0)
    ax.text(0.715, by0 - 0.068, "sg($\\nabla\\!\\cdot\\!\\mathbf{F}'(\\hat{u}_{\\mathbf{0}})$)", fontsize=9.8, color="#9A3F00",
            ha="left", va="center")


def _draw_panel_b(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.03, 0.96, "(b) Three-way hybrid DWR partition & feedback",
        fontsize=12.6, fontweight="bold", color=C_DARK, va="top", ha="left",
    )

    gx0, gy0 = 0.13, 0.36
    gw_act, gw_kt = 0.48, 0.29
    gh_act, gh_p = 0.27, 0.22

    # 4 disjoint shells
    ax.add_patch(Rectangle((gx0, gy0), gw_act, gh_act, facecolor=C_NAVY, edgecolor="white", lw=1.6, zorder=2))
    ax.add_patch(Rectangle((gx0 + gw_act, gy0), gw_kt, gh_act, facecolor=C_SKY, edgecolor="white", lw=1.6, zorder=2))
    ax.add_patch(Rectangle((gx0, gy0 + gh_act), gw_act, gh_p, facecolor=C_AMBER, edgecolor="white", lw=1.6, zorder=2))
    ax.add_patch(Rectangle((gx0 + gw_act, gy0 + gh_act), gw_kt, gh_p, facecolor=C_GRAY, edgecolor="white", lw=1.6, zorder=2))

    # Crisp thin coordinate axes
    _arrow(ax, (gx0 - 0.006, gy0 - 0.004), (gx0 + gw_act + gw_kt + 0.055, gy0 - 0.004), C_DARK, lw=1.3, mut=12.0, zorder=4)
    _arrow(ax, (gx0 - 0.006, gy0 - 0.004), (gx0 - 0.006, gy0 + gh_act + gh_p + 0.06), C_DARK, lw=1.3, mut=12.0, zorder=4)

    ax.text(gx0 + (gw_act + gw_kt) / 2, gy0 - 0.056, "Temporal chaos modes ($K_t \\to K_t^{\\mathrm{ref}}$)",
            fontsize=10.5, color=C_DARK, ha="center", va="top")
    ax.text(gx0 - 0.062, gy0 + (gh_act + gh_p) / 2, "Chaos order ($P \\to P^{\\mathrm{ref}}$)",
            fontsize=10.5, color=C_DARK, ha="center", va="center", rotation=90)
    ax.text(gx0 + gw_act, gy0 - 0.018, "$K_t$", fontsize=10.4, color=C_DARK, ha="center", va="top")
    ax.text(gx0 - 0.018, gy0 + gh_act, "$P$", fontsize=10.4, color=C_DARK, ha="right", va="center")

    # Shell labels (includes + eta_NN^hess in Panel b!)
    ax.text(gx0 + gw_act / 2, gy0 + gh_act / 2,
            "$\\mathcal{J}_{\\mathrm{act}}$ ($\\hat{u}_\\alpha \\neq 0$)\nAdjoint $z_{\\mathrm{act}}$ + tangent $\\tilde{e}_{\\mathrm{NN}}$\n$\\eta_{\\mathrm{NN}}^{(2)} = \\eta_{\\mathrm{NN}}^{(1)} + Q(\\tilde{e}_{\\mathrm{NN}}) + \\eta_{\\mathrm{NN}}^{\\mathrm{hess}}$",
            fontsize=10.3, color="white", ha="center", va="center", linespacing=1.24, fontweight="bold", zorder=3)
    ax.text(gx0 + gw_act + gw_kt / 2, gy0 + gh_act / 2,
            "$\\mathcal{J}_{\\Delta K_t}$ ($\\hat{u}_\\alpha \\equiv 0$)\nTangent $\\tilde{e}_{\\Delta K_t}$\n$Q(\\tilde{e}_{\\Delta K_t}) + \\eta_{K_t}^{\\mathrm{fb}}$",
            fontsize=10.6, color=C_DARK, ha="center", va="center", linespacing=1.20, zorder=3)
    ax.text(gx0 + gw_act / 2, gy0 + gh_act + gh_p / 2,
            "$\\mathcal{J}_{\\Delta P}$ ($\\hat{u}_\\alpha \\equiv 0$)\nTangent $\\tilde{e}_{\\Delta P}$\n$Q(\\tilde{e}_{\\Delta P}) + \\eta_P^{\\mathrm{fb}}$",
            fontsize=10.6, color=C_DARK, ha="center", va="center", linespacing=1.20, zorder=3)
    ax.text(gx0 + gw_act + gw_kt / 2, gy0 + gh_act + gh_p / 2,
            "$\\mathcal{J}_{\\mathrm{corner}}$\nCross-term\nshell $\\eta_{\\mathrm{corner}}^{\\mathrm{net}}$",
            fontsize=10.5, color="#374151", ha="center", va="center", linespacing=1.18, zorder=3)

    # Back-reaction curved arrows into J_act
    _arrow(ax, (gx0 + gw_act + 0.035, gy0 + gh_act - 0.032),
           (gx0 + gw_act - 0.042, gy0 + gh_act - 0.032), C_ORANGE, lw=1.7, rad=0.38, mut=11.0, zorder=6)
    _arrow(ax, (gx0 + 0.045, gy0 + gh_act + 0.035),
           (gx0 + 0.045, gy0 + gh_act - 0.040), C_ORANGE, lw=1.7, rad=0.38, mut=11.0, zorder=6)
    ax.text(gx0 + gw_act, gy0 + gh_act + 0.022, "$\\eta_S^{\\mathrm{fb}}$",
            fontsize=10.8, color=C_ORANGE, fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_ORANGE, lw=0.7, alpha=0.95), zorder=7)

    # Bottom decision box
    dec_y, dec_h = 0.032, 0.180
    ax.add_patch(FancyBboxPatch((0.025, dec_y), 0.95, dec_h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor=C_LIGHT_BG, edgecolor=C_NAVY, lw=1.15, zorder=2))
    ax.text(0.50, dec_y + dec_h - 0.018, "Algorithm 1: Anisotropic Refinement & Regime Monitor",
            fontsize=11.0, fontweight="bold", color=C_NAVY, ha="center", va="top")
    ax.text(0.50, dec_y + 0.090,
            "Axis $= \\arg\\max\\{|\\eta_{\\mathrm{NN}}^{(2)}|,\\; |\\eta_{K_t}^{\\mathrm{net}}|,\\; |\\eta_P^{\\mathrm{net}}|,\\; |\\eta_{\\mathrm{corner}}^{\\mathrm{net}}|\\}$",
            fontsize=10.5, color=C_DARK, ha="center", va="center")
    ax.text(0.50, dec_y + 0.030,
            "Regime flags: $\\rho_{\\mathrm{lin}}$, $\\kappa_S$, $\\langle D_{2,2}\\rangle > \\tau_{\\mathrm{cl}}$",
            fontsize=10.2, color="#334155", ha="center", va="center")

    _arrow(ax, (0.50, gy0 - 0.112), (0.50, dec_y + dec_h + 0.015), C_NAVY, lw=1.3, mut=11.0)


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 4.75))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.02, wspace=0.05)
    _draw_panel_a(ax_a)
    _draw_panel_b(ax_b)
    fig.add_artist(plt.Line2D([0.495, 0.495], [0.05, 0.94], color="#CBD5E1", lw=0.8, transform=fig.transFigure))

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Generated {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
