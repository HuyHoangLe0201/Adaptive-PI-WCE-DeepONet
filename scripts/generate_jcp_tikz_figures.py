"""Generate JCP-standard standalone LaTeX/TikZ+PGFPlots figure sources (Figs. 1-7).

All data are loaded verbatim from results/frozen/*.json and results/frozen/fields_2d_fig7.npz.
Outputs:
  paper/figures_tex/fig1_method_schematic.tex .. fig7_physical_fields_2d.tex
  paper/figures_tex/data/*.dat (decoupled PGFPlots tables)
  paper/figures_tex/data/fig7_panel_[a-h].png and fig7_cb_[a-h].png (300-DPI borderless raster layers)

Width standard: jcp_full = 165.1 mm (1:1 physical width for Elsevier cas-sc / JCP).
Typography: mathptmx (Times text + math), pure black labels, minimalist monochrome + 2 muted editorial accents.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "frozen"
OUT_DIR = ROOT / "paper" / "figures_tex"
DATA_DIR = OUT_DIR / "data"

# Skill path for deterministic .dat helpers (optional import with safe fallback)
SKILL_SCRIPTS = Path(r"C:\Users\Le Huy Hoang\.gemini\config\skills\scientific-figures-tables\scripts")
if SKILL_SCRIPTS.exists():
    sys.path.insert(0, str(SKILL_SCRIPTS))
try:
    from tikz_fig_kit import write_closed_band_dat, write_pgfplots_dat
except Exception:  # pragma: no cover
    def write_pgfplots_dat(path, columns):
        keys = list(columns.keys())
        n = len(columns[keys[0]])
        lines = [" ".join(keys)]
        for i in range(n):
            row = []
            for k in keys:
                v = columns[k][i]
                row.append(f"{v:.8g}" if isinstance(v, (float, np.floating)) else str(v))
            lines.append(" ".join(row))
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_closed_band_dat(path, xs, lower, upper):
        lines = ["x y"]
        for x, lo in zip(xs, lower):
            lines.append(f"{float(x):.8g} {float(lo):.8g}")
        for x, hi in zip(reversed(list(xs)), reversed(list(upper))):
            lines.append(f"{float(x):.8g} {float(hi):.8g}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# Shared Nature / Nature Computational Science standalone preamble (165.1 mm physical width, Times mathptmx, pure black text)
def _preamble(height_mm: float, width_mm: float = 165.1, extra_pgf: str = "") -> str:
    return rf"""\documentclass[10pt]{{article}}
\usepackage[paperwidth={width_mm:.1f}mm,paperheight={height_mm:.1f}mm,margin=0pt]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{mathptmx,amsmath,amssymb,graphicx,tikz,pgfplots}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,calc,positioning,patterns,backgrounds,plotmarks,decorations.pathreplacing}}
\pagestyle{{empty}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\topskip}}{{0pt}}
\newcommand{{\ntag}}[1]{{{{\fontsize{{8.5}}{{9.0}}\selectfont\bfseries #1}}\hspace{{1.4mm}}}}
\newcommand{{\ntags}}[1]{{{{\fontsize{{7.4}}{{7.8}}\selectfont\bfseries #1}}\hspace{{1.0mm}}}}

% Pin math sizes so subscripts/superscripts stay >= 6.1 pt (6.08 PDF bp) at 1:1 width
\DeclareMathSizes{{8.5}}{{8.5}}{{6.5}}{{6.1}}
\DeclareMathSizes{{8.0}}{{8.0}}{{6.4}}{{6.1}}
\DeclareMathSizes{{7.6}}{{7.6}}{{6.3}}{{6.1}}
\DeclareMathSizes{{7.4}}{{7.4}}{{6.2}}{{6.1}}
\DeclareMathSizes{{7.2}}{{7.2}}{{6.2}}{{6.1}}
\DeclareMathSizes{{7.0}}{{7.0}}{{6.1}}{{6.1}}
\DeclareMathSizes{{6.8}}{{6.8}}{{6.1}}{{6.1}}
\DeclareMathSizes{{6.6}}{{6.6}}{{6.1}}{{6.1}}
\DeclareMathSizes{{6.5}}{{6.5}}{{6.1}}{{6.1}}
\DeclareMathSizes{{6.4}}{{6.4}}{{6.1}}{{6.1}}
\DeclareMathSizes{{6.3}}{{6.3}}{{6.1}}{{6.1}}
\DeclareMathSizes{{6.2}}{{6.2}}{{6.1}}{{6.1}}
\DeclareMathSizes{{6.1}}{{6.1}}{{6.1}}{{6.1}}

% Minimalist structured palette (monochrome hierarchy + 2 muted editorial accents)
\definecolor{{inkDark}}{{HTML}}{{2B2B2B}}
\definecolor{{inkMid}}{{HTML}}{{6E6E6E}}
\definecolor{{inkLight}}{{HTML}}{{B0B0B0}}
\definecolor{{inkRule}}{{HTML}}{{D4D7DC}}
\definecolor{{inkBlue}}{{HTML}}{{1D4E89}}
\definecolor{{inkRust}}{{HTML}}{{9E3B2B}}

\pgfplotsset{{
  jcpaxis/.style={{
    scale only axis=true,
    axis lines=box,
    xtick pos=bottom,
    ytick pos=left,
    axis background/.style={{fill=white}},
    axis line style={{black!85, line width=0.48pt}},
    tick align=inside,
    major tick length=1.6pt,
    minor tick style={{draw=none}},
    tick style={{black!85, line width=0.40pt}},
    tick label style={{font=\fontsize{{6.4}}{{7.0}}\selectfont, text=black}},
    xmajorgrids=false,
    ymajorgrids=true,
    major grid style={{densely dotted, black!14, line width=0.32pt}},
    every axis x label/.style={{at={{(ticklabel cs:0.5)}}, anchor=north, yshift=-1.6pt, font=\fontsize{{7.2}}{{7.8}}\selectfont, text=black}},
    every axis y label/.style={{at={{(ticklabel cs:0.5)}}, rotate=90, anchor=south, yshift=1.8pt, font=\fontsize{{7.2}}{{7.8}}\selectfont, text=black}},
  }},
  jcpopen/.style={{
    jcpaxis,
    axis lines=left,
    axis line style={{black!85, line width=0.48pt, -}},
    tick align=outside,
    major tick length=1.6pt,
    enlarge x limits=0.06,
  }},
  jcpbar/.style={{
    jcpaxis,
    axis x line*=bottom,
    axis y line*=left,
    axis line style={{black!85, line width=0.48pt}},
    tick align=outside,
    major tick length=1.6pt,
    enlarge x limits=0.10,
    x tick style={{draw=none}},
  }},{extra_pgf}
}}

\begin{{document}}
\noindent\begin{{tikzpicture}}[
  x=1mm, y=1mm,
  paneltitle/.style={{font=\normalfont\fontsize{{7.2}}{{7.8}}\selectfont, text=black, anchor=west}},
  paneltag/.style={{font=\fontsize{{8.5}}{{9.0}}\selectfont\bfseries, text=black, anchor=base west, inner sep=0pt}},
  panelsub/.style={{font=\normalfont\fontsize{{7.2}}{{7.8}}\selectfont, text=black, anchor=base west, inner sep=0pt}},
  keytxt/.style={{font=\fontsize{{6.2}}{{6.7}}\selectfont, text=black, anchor=center}},
  lbl/.style={{font=\fontsize{{6.2}}{{6.8}}\selectfont, text=black, align=center}},
  lbls/.style={{font=\fontsize{{6.2}}{{6.7}}\selectfont, text=black, align=center}},
  valtop/.style={{font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west, rotate=90, inner sep=0.4pt}},
]
\useasboundingbox (0,0) rectangle ({width_mm:.1f},{height_mm:.1f});
\fill[white] (0,0) rectangle ({width_mm:.1f},{height_mm:.1f});
"""


_FOOTER = r"""\end{tikzpicture}
\end{document}
"""


def _load_json(name: str) -> dict:
    p = FROZEN / name
    if not p.exists():
        raise FileNotFoundError(f"Missing frozen JSON: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: Pure SIAM/JCP mathematical schematic (165.1 x 69.0 mm)
# ---------------------------------------------------------------------------
def build_fig1() -> None:
    H = 69.0
    xs = np.linspace(0.0, 1.0, 240)
    amp = 0.22
    x_shift = 0.12
    t_end = 0.50  # < breaking time t_b = 1 / (2*pi*amp) ~ 0.7234 (zero crossings)

    # Exact Burgers divergence -d(u_0)/dx and true unit-mean weights (c = 2.0)
    div_neg = -2.0 * np.pi * amp * np.cos(2.0 * np.pi * (xs - x_shift))
    psi_pos = np.maximum(div_neg, 0.0)
    c_focus = 2.0
    w_comp_raw = 1.0 + c_focus * (psi_pos ** 2) / (float(np.mean(psi_pos ** 2)) + 1e-8)
    w_comp_unit = w_comp_raw / (float(np.mean(w_comp_raw)) + 1e-8)
    w_unsig_raw = 1.0 + c_focus * (div_neg ** 2) / (float(np.mean(div_neg ** 2)) + 1e-8)
    w_unsig_unit = w_unsig_raw / (float(np.mean(w_unsig_raw)) + 1e-8)

    write_pgfplots_dat(DATA_DIR / "fig1_weight_comp.dat", {"x": xs, "w": w_comp_unit})
    write_pgfplots_dat(DATA_DIR / "fig1_weight_unsig.dat", {"x": xs, "w": w_unsig_unit})
    write_closed_band_dat(
        DATA_DIR / "fig1_weight_excess.dat",
        xs,
        np.ones_like(xs),
        np.maximum(w_comp_unit, 1.0),
    )

    # Exact periodic compressive interval where -du_0/dx > 0
    x_l = x_shift + 0.25         # 0.37
    x_r = x_shift + 0.75         # 0.87
    x_shock = 0.5 * (x_l + x_r)  # 0.62
    x_l_top = x_l + t_end * amp * np.sin(2.0 * np.pi * (x_l - x_shift))
    x_r_top = x_r + t_end * amp * np.sin(2.0 * np.pi * (x_r - x_shift))

    # Inline closed polygon for rarefaction waste (w_unsig > 1 on x in [0, x_l])
    rare_idx = np.where((xs <= x_l) & (w_unsig_unit >= 1.0))[0]
    rare_step = max(1, len(rare_idx) // 24)
    rare_sub = list(rare_idx[::rare_step])
    if rare_idx[-1] not in rare_sub:
        rare_sub.append(int(rare_idx[-1]))
    unsig_rare_poly = " -- ".join(
        [f"(axis cs:{xs[rare_sub[0]]:.4f},1.0)"]
        + [f"(axis cs:{xs[i]:.4f},{w_unsig_unit[i]:.4f})" for i in rare_sub]
        + [f"(axis cs:{xs[rare_sub[-1]]:.4f},1.0)"]
    ) + " -- cycle"

    # Periodic wrap-around characteristic rays so no empty wedge appears near x = 1
    ray_lines = []
    for x0 in np.arange(-0.35, 1.35 + 1e-9, 1.0 / 22.0):
        u0 = amp * np.sin(2.0 * np.pi * (x0 - x_shift))
        x1 = x0 + t_end * u0
        x0_mod = x0 % 1.0
        if x_l - 1e-9 <= x0_mod <= x_r + 1e-9:
            style = "inkDark, line width=0.48pt"
        else:
            style = "inkLight, line width=0.40pt"
        ray_lines.append(f"  \\draw[{style}] (axis cs:{x0:.4f},0) -- (axis cs:{x1:.4f},{t_end:.4f});")
    rays_tikz = "\n".join(ray_lines)

    # Exact mm positions of compressive support boundaries (Tier 1 & Tier 2 share at.x=11.0, width=63.0)
    ax_x0 = 11.0
    ax_w = 63.0
    x_l_mm = ax_x0 + x_l * ax_w
    x_r_mm = ax_x0 + x_r * ax_w

    tex = _preamble(H) + rf"""
% ==================== PANEL a ====================
\node[paneltitle] at (2.0, 66.2) {{\ntag{{a}}Decoupled compressive calibration}};

% Tier 1: Periodic Burgers characteristics (x, t)
\begin{{axis}}[
  at={{(11.0mm,43.5mm)}}, anchor=south west, width=63.0mm, height=19.0mm,
  scale only axis=true,
  xmin=0, xmax=1, ymin=0, ymax=0.90,
  axis lines=none,
  axis background/.style={{fill=white}},
  clip=true,
]
  % Shaded converging shock corridor polygon
  \fill[inkBlue, fill opacity=0.10]
    (axis cs:{x_l:.4f},0) -- (axis cs:{x_r:.4f},0)
    -- (axis cs:{x_r_top:.4f},{t_end:.4f}) -- (axis cs:{x_l_top:.4f},{t_end:.4f}) -- cycle;
{rays_tikz}
  % Corridor boundary rays, narrow viscous shock-layer core, and central shock focus line
  \draw[inkBlue, line width=0.68pt] (axis cs:{x_l:.4f},0) -- (axis cs:{x_l_top:.4f},{t_end:.4f});
  \draw[inkBlue, line width=0.68pt] (axis cs:{x_r:.4f},0) -- (axis cs:{x_r_top:.4f},{t_end:.4f});
  \fill[inkBlue, fill opacity=0.14]
    (axis cs:{x_shock-0.015:.4f},0) rectangle (axis cs:{x_shock+0.015:.4f},{t_end:.4f});
  \draw[inkBlue, densely dashed, line width=0.85pt] (axis cs:{x_shock:.4f},0) -- (axis cs:{x_shock:.4f},{t_end:.4f});

  % Geometric advection / divergence arrows in headroom above characteristic tips
  \draw[-{{Stealth[length=1.15mm,width=0.85mm]}}, inkMid, line width=0.55pt]
    (axis cs:0.135,0.562) -- (axis cs:0.065,0.562);
  \draw[-{{Stealth[length=1.15mm,width=0.85mm]}}, inkMid, line width=0.55pt]
    (axis cs:0.165,0.562) -- (axis cs:0.235,0.562);
  \draw[-{{Stealth[length=1.2mm,width=0.9mm]}}, inkBlue, line width=0.65pt]
    (axis cs:0.50,0.562) -- (axis cs:0.595,0.562);
  \draw[-{{Stealth[length=1.2mm,width=0.9mm]}}, inkBlue, line width=0.65pt]
    (axis cs:0.74,0.562) -- (axis cs:0.645,0.562);

  % Headroom annotations
  \node[font=\fontsize{{6.1}}{{6.6}}\selectfont, text=black, anchor=north, align=center]
    at (axis cs:0.16,0.90) {{Rarefaction\\$\nabla\!\cdot\!\mathbf{{F}}'>0$}};
  \node[font=\fontsize{{6.1}}{{6.6}}\selectfont, text=black, anchor=north, align=center]
    at (axis cs:{x_shock:.4f},0.90) {{Compression\\$(-\nabla\!\cdot\!\mathbf{{F}}')_+>0$}};
\end{{axis}}
% Explicit truncated Tier-1 axes stopping cleanly at t = 0.53 (zero wasted spine into headroom)
\draw[black!85, line width=0.48pt] (11.0, 43.5) -- (74.0, 43.5);
\draw[black!85, line width=0.48pt] (11.0, 43.5) -- (11.0, 54.69);
\draw[black!85, line width=0.40pt] (11.0, 43.5) -- (10.1, 43.5);
\draw[black!85, line width=0.40pt] (11.0, 54.06) -- (10.1, 54.06);
\node[font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black, anchor=east, inner sep=0.6pt] at (9.9, 43.5) {{0}};
\node[font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black, anchor=east, inner sep=0.6pt] at (9.9, 54.06) {{0.5}};
\node[font=\fontsize{{6.5}}{{7.0}}\selectfont, text=black, rotate=90, anchor=south] at (5.4, 49.0) {{$t$}};

% Vertical alignment guides connecting compressive corridor base to weight profile
\draw[inkBlue!40, densely dotted, line width=0.45pt] ({x_l_mm:.2f}, 43.5) -- ({x_l_mm:.2f}, 40.5);
\draw[inkBlue!40, densely dotted, line width=0.45pt] ({x_r_mm:.2f}, 43.5) -- ({x_r_mm:.2f}, 40.5);

% Tier 2: True unit-mean weight profiles w(x) (c = 2)
\begin{{axis}}[
  at={{(11.0mm,24.8mm)}}, anchor=south west, width=63.0mm, height=15.7mm,
  scale only axis=true,
  xmin=0, xmax=1, ymin=0, ymax=3.45,
  xtick={{0,0.5,1}},
  ytick={{0,1,2,3}},
  tick align=outside,
  major tick length=1.4pt,
  tick style={{black!85, line width=0.40pt}},
  tick label style={{font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black}},
  axis lines=left,
  axis line style={{black!85, line width=0.48pt, -}},
  axis background/.style={{fill=white}},
  clip=true,
]
  \draw[inkBlue!40, densely dotted, line width=0.45pt] (axis cs:{x_l:.4f},0) -- (axis cs:{x_l:.4f},3.45);
  \draw[inkBlue!40, densely dotted, line width=0.45pt] (axis cs:{x_r:.4f},0) -- (axis cs:{x_r:.4f},3.45);
  \fill[inkRust, fill opacity=0.09] {unsig_rare_poly};
  \addplot[fill=inkBlue, fill opacity=0.13, draw=none] table[x=x, y=y]{{data/fig1_weight_excess.dat}} -- cycle;
  \draw[inkMid, dashed, line width=0.68pt] (axis cs:0,1.0) -- (axis cs:1,1.0);
  \addplot[inkRust, dashed, line width=0.82pt] table[x=x, y=w]{{data/fig1_weight_unsig.dat}};
  \addplot[inkBlue, line width=1.12pt] table[x=x, y=w]{{data/fig1_weight_comp.dat}};

  % Direct curve labels in open space
  \node[font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black, anchor=south]
    at (axis cs:0.13,1.80) {{$w_{{\mathrm{{unsig}}}}$}};
  \node[font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black, anchor=west]
    at (axis cs:0.74,2.50) {{$w_{{\mathrm{{comp}}}}$}};
  \node[font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black, anchor=south east, fill=white, fill opacity=0.85, text opacity=1, inner sep=0.5pt]
    at (axis cs:0.995,1.18) {{$w_{{\mathbf{{0}}}}\!\equiv\!1$}};
\end{{axis}}
\node[font=\fontsize{{6.5}}{{7.0}}\selectfont, text=black, rotate=90, anchor=south] at (5.4, 32.6) {{$w(x)$}};
\node[font=\fontsize{{6.5}}{{7.0}}\selectfont, text=black, anchor=north] at (42.5, 20.6) {{$x\in\mathbb{{T}}_L^d$}};

% Tier 3: Architectural decoupled operator blocks with mode-splitting fork
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (4.0, 8.8) {{$\hat{{u}}_\alpha$}};
\draw[inkDark, line width=0.48pt] (6.4, 8.8) -- (8.2, 8.8);
\draw[-{{Stealth[length=1.15mm,width=0.85mm]}}, inkDark, line width=0.48pt] (8.2, 8.8) -- (8.2, 12.6) -- (10.7, 12.6);
\draw[-{{Stealth[length=1.15mm,width=0.85mm]}}, inkDark, line width=0.48pt] (8.2, 8.8) -- (8.2, 5.0) -- (10.7, 5.0);

% Upper block: mean mode (|alpha| = 0)
\fill[black!5] (10.8, 10.1) rectangle (23.2, 15.1);
\fill[white]   (23.2, 10.1) rectangle (65.0, 15.1);
\draw[inkDark, line width=0.48pt] (10.8, 10.1) rectangle (65.0, 15.1);
\draw[inkDark, line width=0.48pt] (23.2, 10.1) -- (23.2, 15.1);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (17.0, 12.6) {{$|\alpha|=0$}};
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (24.0, 12.6)
  {{$\langle R_{{\mathbf{{0}}}}^2 \rangle_{{\mathbf{{x}}}}$}};
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=east] at (57.2, 12.6)
  {{$(w_{{\mathbf{{0}}}}\!\equiv\!1)$}};
% Inline flat-weight micro-glyph
\draw[black!25, line width=0.28pt] (58.6, 11.4) -- (63.8, 11.4);
\draw[inkMid, dashed, line width=0.72pt] (58.6, 12.6) -- (63.8, 12.6);

% Stop-gradient (sg) visual feed from mean mode to stochastic modes
\draw[-{{Stealth[length=0.85mm,width=0.70mm]}}, inkBlue, densely dashed, line width=0.48pt]
  (30.4, 10.1) -- (30.4, 7.5);
\draw[inkRust, line width=0.52pt] (29.4, 8.98) -- (31.4, 9.28);
\draw[inkRust, line width=0.52pt] (29.4, 8.62) -- (31.4, 8.92);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west, inner sep=0.4pt] at (31.7, 8.8)
  {{$\mathrm{{sg}}(\hat{{u}}_{{\mathbf{{0}}}})$}};

% Lower block: stochastic modes (|alpha| >= 1)
\fill[inkBlue!14] (10.8, 2.5) rectangle (23.2, 7.5);
\fill[inkBlue!5]  (23.2, 2.5) rectangle (65.0, 7.5);
\draw[inkBlue, line width=0.52pt] (10.8, 2.5) rectangle (65.0, 7.5);
\draw[inkBlue, line width=0.52pt] (23.2, 2.5) -- (23.2, 7.5);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (17.0, 5.0) {{$|\alpha|\ge 1$}};
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (23.8, 5.0)
  {{$\langle \mathrm{{sg}}(w_{{\mathrm{{comp}}}})\,R_\alpha^2 \rangle_{{\mathbf{{x}}}} + \lambda_{{\mathrm{{eng}}}}\mathcal{{L}}_{{\mathrm{{eng}}}}$}};
% Inline peaked-weight micro-glyph mirroring w_comp
\draw[black!25, line width=0.28pt] (58.6, 3.6) -- (63.8, 3.6);
\draw[inkMid!55, densely dashed, line width=0.30pt] (58.6, 4.4) -- (63.8, 4.4);
\fill[inkBlue, fill opacity=0.14]
  (58.6, 3.9) -- (60.0, 3.9) .. controls (60.7, 3.9) and (61.1, 6.4) .. (61.8, 6.4)
  .. controls (62.5, 6.4) and (62.9, 3.9) .. (63.8, 3.9) -- cycle;
\draw[inkBlue, line width=0.72pt]
  (58.6, 3.9) -- (60.0, 3.9) .. controls (60.7, 3.9) and (61.1, 6.4) .. (61.8, 6.4)
  .. controls (62.5, 6.4) and (62.9, 3.9) .. (63.8, 3.9);

% Symmetric merge into summing node -> total objective L
\draw[-{{Stealth[length=1.15mm,width=0.85mm]}}, inkDark, line width=0.48pt]
  (65.0, 12.6) -- (68.2, 12.6) -- (68.2, 10.35);
\draw[-{{Stealth[length=1.15mm,width=0.85mm]}}, inkBlue, line width=0.52pt]
  (65.0, 5.0) -- (68.2, 5.0) -- (68.2, 7.25);
\fill[white] (68.2, 8.8) circle (1.55mm);
\draw[inkDark, line width=0.48pt] (68.2, 8.8) circle (1.55mm);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (68.2, 8.8) {{$+$}};
\draw[-{{Stealth[length=1.15mm,width=0.85mm]}}, inkDark, line width=0.48pt]
  (69.75, 8.8) -- (71.7, 8.8);
\node[font=\fontsize{{6.5}}{{7.0}}\selectfont, text=black, anchor=west] at (72.0, 8.8) {{$\mathcal{{L}}$}};

% ==================== PANEL b ====================
\node[paneltitle] at (81.5, 66.2) {{\ntag{{b}}Three-way hybrid DWR \& adaptive selection}};

% Left half: Zero-occlusion 2.5D isometric subspace prism (shifted -1.5 mm left for extra gap to right blocks)
% Base plane |u_hat_alpha| = 0: three unoccluded omitted-shell tiles with faint 2x2 lattice lines
\fill[black!3] (89.5, 42.1) -- (98.3, 37.7) -- (91.1, 34.1) -- (82.3, 38.5) -- cycle;
\draw[black!12, line width=0.28pt] (93.9, 39.9) -- (86.7, 36.3);
\draw[black!12, line width=0.28pt] (85.9, 40.3) -- (94.7, 35.9);
\draw[inkMid, line width=0.45pt] (89.5, 42.1) -- (98.3, 37.7) -- (91.1, 34.1) -- (82.3, 38.5) -- cycle;
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (90.3, 38.1) {{$\mathcal{{J}}_{{\Delta P}}$}};

\fill[black!5] (98.3, 37.7) -- (107.1, 42.1) -- (114.3, 38.5) -- (105.5, 34.1) -- cycle;
\draw[black!12, line width=0.28pt] (102.7, 39.9) -- (109.9, 36.3);
\draw[black!12, line width=0.28pt] (101.9, 35.9) -- (110.7, 40.3);
\draw[inkMid, line width=0.45pt] (98.3, 37.7) -- (107.1, 42.1) -- (114.3, 38.5) -- (105.5, 34.1) -- cycle;
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (106.3, 38.1) {{$\mathcal{{J}}_{{\Delta K_t}}$}};

\fill[white] (98.3, 37.7) -- (105.5, 34.1) -- (98.3, 30.5) -- (91.1, 34.1) -- cycle;
\draw[black!12, line width=0.28pt] (101.9, 35.9) -- (94.7, 32.3);
\draw[black!12, line width=0.28pt] (94.7, 35.9) -- (101.9, 32.3);
\draw[inkMid, line width=0.45pt] (98.3, 37.7) -- (105.5, 34.1) -- (98.3, 30.5) -- (91.1, 34.1) -- cycle;
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (98.3, 34.1) {{$\mathcal{{J}}_{{\mathrm{{c}}}}$}};

% Extruded 3D prism for active subspace J_act (height h = 8.0 mm) with internal wall lattice lines
\fill[inkBlue!14] (89.5, 42.1) -- (98.3, 37.7) -- (98.3, 45.7) -- (89.5, 50.1) -- cycle;
\draw[inkBlue!34, line width=0.28pt] (93.9, 39.9) -- (93.9, 47.9);
\draw[inkBlue!34, line width=0.28pt] (89.5, 46.1) -- (98.3, 41.7);
\draw[inkBlue, line width=0.58pt] (89.5, 42.1) -- (98.3, 37.7) -- (98.3, 45.7) -- (89.5, 50.1) -- cycle;

\fill[inkBlue!22] (98.3, 37.7) -- (107.1, 42.1) -- (107.1, 50.1) -- (98.3, 45.7) -- cycle;
\draw[inkBlue!34, line width=0.28pt] (102.7, 39.9) -- (102.7, 47.9);
\draw[inkBlue!34, line width=0.28pt] (98.3, 41.7) -- (107.1, 46.1);
\draw[inkBlue, line width=0.58pt] (98.3, 37.7) -- (107.1, 42.1) -- (107.1, 50.1) -- (98.3, 45.7) -- cycle;

\fill[inkBlue!7] (98.3, 54.5) -- (107.1, 50.1) -- (98.3, 45.7) -- (89.5, 50.1) -- cycle;
\draw[inkBlue, line width=0.65pt] (98.3, 54.5) -- (107.1, 50.1) -- (98.3, 45.7) -- (89.5, 50.1) -- cycle;

\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (98.3, 51.0) {{$\mathcal{{J}}_{{\mathrm{{act}}}}$}};
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (98.3, 48.2) {{$\hat{{u}}_\alpha\!\neq\!0$}};

% Coordinate axes
\draw[-{{Stealth[length=1.35mm,width=0.95mm]}}, black!80, line width=0.50pt] (98.3, 54.5) -- (98.3, 59.7);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (99.4, 59.1) {{$|\hat{{u}}_\alpha|$}};

\draw[-{{Stealth[length=1.3mm,width=0.9mm]}}, black!80, line width=0.48pt] (82.3, 38.5) -- (80.3, 37.5);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south east, inner sep=1pt] at (88.3, 42.9) {{$P$}};
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south east, inner sep=1pt] at (82.1, 38.9) {{$P^{{\mathrm{{ref}}}}$}};

\draw[-{{Stealth[length=1.3mm,width=0.9mm]}}, black!80, line width=0.48pt] (114.3, 38.5) -- (116.3, 37.5);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south west, inner sep=1pt] at (108.3, 42.9) {{$K_t$}};
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south west, inner sep=1pt] at (114.7, 38.9) {{$K_t^{{\mathrm{{ref}}}}$}};

% Curved nonlinear back-reaction arcs from flat shells onto raised active walls
\draw[-{{Stealth[length=1.25mm,width=0.9mm]}}, inkRust, line width=0.75pt]
  (88.1, 39.3) to[out=105, in=195] (92.7, 44.7);
\draw[-{{Stealth[length=1.25mm,width=0.9mm]}}, inkRust, line width=0.75pt]
  (108.5, 39.3) to[out=75, in=-15] (103.9, 44.7);

% Quadratic-lift / vanishing-gradient parabola micro-diagram (shifted +1.3 mm up, well clear of y=18.6 rail)
\draw[-{{Stealth[length=1.1mm,width=0.8mm]}}, black!80, line width=0.45pt] (82.5, 23.7) -- (96.5, 23.7);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (96.8, 23.7) {{$u_\alpha$}};
\draw[-{{Stealth[length=1.1mm,width=0.8mm]}}, black!80, line width=0.45pt] (88.3, 22.9) -- (88.3, 30.2);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=east] at (87.8, 29.8) {{$Q$}};

\draw[inkDark, line width=0.68pt, domain=-5.2:5.6, samples=40]
  plot ({{88.3 + \x}}, {{23.7 + 0.185*\x*\x}});

% Horizontal tangent at vertex u_alpha = 0 showing vanishing first-order DWR
\draw[inkRust, densely dashed, line width=0.68pt] (83.9, 23.7) -- (92.7, 23.7);
\fill[inkRust, draw=white, line width=0.25pt] (88.3, 23.7) circle (0.52mm);

% Vertical quadratic lift chord at u_alpha = e_tilde_S
\draw[black!75, line width=0.40pt] (93.3, 23.3) -- (93.3, 23.7);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (93.3, 21.8) {{$\tilde{{e}}_S$}};
\draw[-{{Stealth[length=1.15mm,width=0.85mm]}}, inkBlue, line width=0.72pt] (93.3, 23.8) -- (93.3, 28.15);
\fill[inkBlue, draw=white, line width=0.25pt] (93.3, 28.33) circle (0.48mm);

% Paired concise mathematical identities next to parabola with inline visual key swatches
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (105.6, 28.4)
  {{$\alpha\notin\mathcal{{J}}_{{\mathrm{{act}}}}$}};
\draw[inkRust, densely dashed, line width=0.65pt] (102.2, 25.5) -- (104.8, 25.5);
\fill[inkRust] (103.5, 25.5) circle (0.36mm);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (105.6, 25.5)
  {{$\nabla_{{u_\alpha}}Q(\hat{{u}})\equiv 0$}};
\draw[-{{Stealth[length=0.95mm,width=0.72mm]}}, inkBlue, line width=0.68pt]
  (103.5, 21.6) -- (103.5, 23.6);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (105.6, 22.6)
  {{$Q_S(\tilde{{e}}_S)>0$}};

% Right half: Two coupled geometric operator blocks (x in [121.4, 161.2], width 39.8 mm)
% Upper block: Active subspace (J_act)
\fill[inkBlue!13] (121.4, 56.7) rectangle (161.2, 60.5);
\fill[inkBlue!4]  (121.4, 43.0) rectangle (161.2, 56.7);
\draw[inkBlue, line width=0.52pt] (121.4, 43.0) rectangle (161.2, 60.5);
\draw[inkBlue, line width=0.52pt] (121.4, 56.7) -- (161.2, 56.7);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (122.4, 58.6)
  {{Active subspace ($\mathcal{{J}}_{{\mathrm{{act}}}}$)}};
% Inline [0, T] time-rail header aligned vertically with flow arrows [154.6, 158.8]
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (153.5, 58.6) {{$0$}};
\draw[black!45, line width=0.35pt] (154.6, 58.6) -- (158.8, 58.6);
\draw[black!45, line width=0.35pt] (154.6, 57.9) -- (154.6, 59.3);
\draw[black!45, line width=0.35pt] (158.8, 57.9) -- (158.8, 59.3);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (160.0, 58.6) {{$T$}};

\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (122.4, 54.0)
  {{$-\partial_t z_{{\mathrm{{act}}}} + \mathcal{{A}}_{{\hat{{u}}}}^{{\,\star}} z_{{\mathrm{{act}}}} = 2M_q\hat{{u}}$}};
% Backward time-flow arrow for adjoint z_act
\draw[inkRust, line width=0.55pt] (158.8, 53.3) -- (158.8, 54.7);
\draw[-{{Stealth[length=1.15mm,width=0.82mm]}}, inkRust, line width=0.68pt] (158.8, 54.0) -- (154.6, 54.0);

\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (122.4, 49.8)
  {{$\partial_t \tilde{{e}}_{{\mathrm{{NN}}}} + \mathcal{{A}}_{{\hat{{u}}}}\tilde{{e}}_{{\mathrm{{NN}}}} = -R_{{\mathrm{{act}}}}(\hat{{u}})$}};
% Forward time-flow arrow for active tangent e_tilde_NN
\draw[inkBlue, line width=0.55pt] (154.6, 49.1) -- (154.6, 50.5);
\draw[-{{Stealth[length=1.15mm,width=0.82mm]}}, inkBlue, line width=0.68pt] (154.6, 49.8) -- (158.8, 49.8);

\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (122.4, 45.4)
  {{$\eta_{{\mathrm{{NN}}}}^{{(2)}} = \eta_{{\mathrm{{NN}}}}^{{(1)}} + Q_{{\mathrm{{act}}}}(\tilde{{e}}_{{\mathrm{{NN}}}}) + \eta_{{\mathrm{{NN}}}}^{{\mathrm{{hess}}}}$}};

% Single vertical inkRust feedback coupling arrow (only eta_S^fb label in Panel b)
\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, inkRust, line width=0.82pt]
  (141.3, 36.8) -- (141.3, 43.0);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (142.7, 39.9)
  {{$\eta_S^{{\mathrm{{fb}}}}$}};

% Lower block: Omitted shells
\fill[black!7] (121.4, 33.0) rectangle (161.2, 36.8);
\fill[black!2] (121.4, 23.9) rectangle (161.2, 33.0);
\draw[inkDark, line width=0.48pt] (121.4, 23.9) rectangle (161.2, 36.8);
\draw[inkDark, line width=0.48pt] (121.4, 33.0) -- (161.2, 33.0);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (122.4, 34.9)
  {{Omitted shells ($S\in\{{\Delta K_t,\Delta P,\mathrm{{c}}\}}$)}};
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (122.4, 30.5)
  {{$\partial_t \tilde{{e}}_\alpha + \mathcal{{A}}_{{\hat{{u}},\alpha}}^{{\,\mathrm{{shell}}}}\tilde{{e}}_\alpha = -R_{{\mathrm{{ref}},\alpha}}$}};
% Forward time-flow arrow for shell tangents e_tilde_alpha
\draw[inkDark, line width=0.52pt] (154.6, 29.8) -- (154.6, 31.2);
\draw[-{{Stealth[length=1.15mm,width=0.82mm]}}, inkDark, line width=0.65pt] (154.6, 30.5) -- (158.8, 30.5);

\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west] at (122.4, 26.2)
  {{$\eta_S^{{\mathrm{{net}}}} = Q_S(\tilde{{e}}_S) + \eta_S^{{\mathrm{{fb}}}}$}};
% Lower-triangular 3x3 shell-cascade matrix glyph with sequential elimination arrow
\draw[-{{Stealth[length=0.95mm,width=0.72mm]}}, inkDark, line width=0.45pt]
  (154.6, 28.6) -- (154.6, 24.8);
\fill[white] (155.8, 24.6) rectangle (160.0, 28.8);
\fill[inkDark!45] (155.8, 27.4) rectangle (157.2, 28.8);
\fill[inkDark!45] (157.2, 26.0) rectangle (158.6, 27.4);
\fill[inkDark!45] (158.6, 24.6) rectangle (160.0, 26.0);
\fill[inkDark!16] (155.8, 26.0) rectangle (157.2, 27.4);
\fill[inkDark!16] (155.8, 24.6) rectangle (157.2, 26.0);
\fill[inkDark!16] (157.2, 24.6) rectangle (158.6, 26.0);
\draw[black!20, line width=0.25pt] (157.2, 24.6) -- (157.2, 28.8);
\draw[black!20, line width=0.25pt] (158.6, 24.6) -- (158.6, 28.8);
\draw[black!20, line width=0.25pt] (155.8, 26.0) -- (160.0, 26.0);
\draw[black!20, line width=0.25pt] (155.8, 27.4) -- (160.0, 27.4);
\draw[inkDark, line width=0.40pt] (155.8, 24.6) rectangle (160.0, 28.8);

% Bottom two-stage synthesis & selection strip with symmetric planar dual-feed (zero crossings)
\draw[-{{Stealth[length=1.25mm,width=0.9mm]}}, inkDark, line width=0.48pt]
  (141.3, 23.9) -- (141.3, 18.6) -- (98.0, 18.6) -- (98.0, 15.0);
\draw[-{{Stealth[length=1.25mm,width=0.9mm]}}, inkBlue, line width=0.52pt]
  (161.2, 45.4) -- (163.6, 45.4) -- (163.6, 17.0) -- (105.0, 17.0) -- (105.0, 15.0);

% Left synthesis block
\fill[white] (81.5, 2.2) rectangle (121.0, 15.0);
\draw[inkDark, line width=0.48pt] (81.5, 2.2) rectangle (121.0, 15.0);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (101.25, 10.3)
  {{$\displaystyle \Delta Q \approx \eta_{{\mathrm{{NN}}}}^{{(2)}} + \sum_{{S\in\{{\Delta K_t,\Delta P,\mathrm{{c}}\}}}} \eta_S^{{\mathrm{{net}}}}$}};
% 4-segment additive strip echoing the 4 fills of the 2.5D prism (centered at x=101.25)
\fill[inkBlue!18] (87.35, 3.5) rectangle (97.35, 5.3);
\draw[inkBlue, line width=0.45pt] (87.35, 3.5) rectangle (97.35, 5.3);
\fill[black!7] (98.35, 3.5) rectangle (103.95, 5.3);
\draw[inkDark, line width=0.40pt] (98.35, 3.5) rectangle (103.95, 5.3);
\fill[black!3] (103.95, 3.5) rectangle (109.55, 5.3);
\draw[inkDark, line width=0.40pt] (103.95, 3.5) rectangle (109.55, 5.3);
\fill[white] (109.55, 3.5) rectangle (115.15, 5.3);
\draw[inkDark, line width=0.40pt] (109.55, 3.5) rectangle (115.15, 5.3);

% Connector arrow to Alg. 1 block
\draw[-{{Stealth[length=1.3mm,width=0.92mm]}}, inkDark, line width=0.55pt]
  (121.0, 8.6) -- (125.4, 8.6);

% Right selection block (Alg. 1, flush with blue rail at 163.6)
\fill[inkBlue!13] (125.4, 10.0) rectangle (163.6, 15.0);
\fill[inkBlue!4]  (125.4, 2.2)  rectangle (163.6, 10.0);
\draw[inkBlue, line width=0.52pt] (125.4, 2.2) rectangle (163.6, 15.0);
\draw[inkBlue, line width=0.52pt] (125.4, 10.0) -- (163.6, 10.0);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (144.5, 12.5)
  {{Alg.\,1:\; $\arg\max\,\{{|\eta_{{\mathrm{{NN}}}}^{{(2)}}|,\,|\eta_S^{{\mathrm{{net}}}}|\}}$}};
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=center] at (144.5, 7.9)
  {{$\rho_{{\mathrm{{lin}}}},\;\kappa_S;\;\; |\eta_{{\mathrm{{cl}}}}^{{(2,3)}}| > \gamma_{{\mathrm{{cl}}}}|\eta_{{\mathrm{{NN}}}}^{{(2)}}|$}};
% 1D closure-enrichment threshold-gate number line with gamma_cl label
\fill[inkBlue!18] (146.2, 3.3) rectangle (157.8, 4.4);
\draw[-{{Stealth[length=1.0mm,width=0.75mm]}}, black!75, line width=0.42pt]
  (130.6, 3.85) -- (159.4, 3.85);
\draw[black!75, line width=0.42pt] (130.6, 3.35) -- (130.6, 4.35);
\draw[inkRust, densely dashed, line width=0.68pt] (146.2, 2.95) -- (146.2, 4.75);
\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=east, inner sep=0.4pt] at (145.5, 3.85)
  {{$\gamma_{{\mathrm{{cl}}}}$}};
\fill[inkBlue, draw=white, line width=0.25pt] (152.6, 3.85) circle (0.50mm);
""" + _FOOTER
    (OUT_DIR / "fig1_method_schematic.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 2: Burgers synced dual-track ablation + Panel B dumbbell (165.1 x 64.0 mm)
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    H = 61.5
    m2 = _load_json("summary_milestone2_burgers.json")
    s20 = _load_json("summary_s20_burgers_unified_fno.json")
    s25 = _load_json("summary_s25_burgers_rba_fno_v3.json")

    schemes_a = ["uniform", "rad", "unsigned_grad", "signed_comp", "signed_comp_energy"]
    xa = list(range(len(schemes_a)))
    ev_id = [m2["schemes"][s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["mean"] for s in schemes_a]
    ev_id_s = [m2["schemes"][s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["std"] for s in schemes_a]
    ev_od = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["mean"] for s in schemes_a]
    ev_od_s = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["std"] for s in schemes_a]
    bn_id = [m2["schemes"][s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["B_norm"]["mean"] for s in schemes_a]
    bn_id_s = [m2["schemes"][s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["B_norm"]["std"] for s in schemes_a]
    bn_od = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["B_norm"]["mean"] for s in schemes_a]
    bn_od_s = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["B_norm"]["std"] for s in schemes_a]

    write_pgfplots_dat(DATA_DIR / "fig2a.dat", {
        "x": xa, "ev_id": ev_id, "ev_id_s": ev_id_s,
        "ev_od": ev_od, "ev_od_s": ev_od_s,
        "bn_id": bn_id, "bn_id_s": bn_id_s,
        "bn_od": bn_od, "bn_od_s": bn_od_s,
    })

    don, don25 = s20["part_s20a_deeponet"], s25["part_s25a_deeponet"]
    schemes_b = [
        ("uniform", don), ("rba_visit_matched", don25), ("rad_resample", don),
        ("sapinn", don), ("unsigned_grad", don), ("signed_comp", don), ("signed_comp_energy", don),
    ]
    xb = list(range(len(schemes_b)))
    evb_id = [src[s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["mean"] for s, src in schemes_b]
    evb_id_s = [src[s]["regimes"]["ID_nu0.04_sig0.15"]["summary"]["e_var"]["std"] for s, src in schemes_b]
    evb_od = [src[s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["mean"] for s, src in schemes_b]
    evb_od_s = [src[s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["e_var"]["std"] for s, src in schemes_b]

    write_pgfplots_dat(DATA_DIR / "fig2b.dat", {
        "x": xb, "ev_id": evb_id, "ev_id_s": evb_id_s,
        "ev_od": evb_od, "ev_od_s": evb_od_s,
    })

    stems_a_top = "\n".join(
        rf"  \draw[black!20, line width=0.55pt] (axis cs:{i},{vi:.6f}) -- (axis cs:{i},{vo:.6f});"
        for i, (vi, vo) in enumerate(zip(ev_id, ev_od))
    )
    stems_a_bot = "\n".join(
        rf"  \draw[black!20, line width=0.55pt] (axis cs:{i},{bi:.6f}) -- (axis cs:{i},{bo:.6f});"
        for i, (bi, bo) in enumerate(zip(bn_id, bn_od))
    )

    stems_b = "\n".join(
        rf"  \draw[black!20, line width=0.55pt] (axis cs:{i},{vi:.6f}) -- (axis cs:{i},{vo:.6f});"
        for i, (vi, vo) in enumerate(zip(evb_id, evb_od))
    )
    lbl_b_lines = []
    for i, (vi, ei, vo, eo) in enumerate(zip(evb_id, evb_id_s, evb_od, evb_od_s)):
        if vo >= vi:
            lbl_b_lines.append(
                rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:{i},{vo+eo+0.020:.4f}) {{{vo:.3f}}};"
            )
            lbl_b_lines.append(
                rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north, inner sep=0.6pt] at (axis cs:{i},{max(vi-ei-0.020,0.06):.4f}) {{{vi:.3f}}};"
            )
        else:
            lbl_b_lines.append(
                rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:{i},{vi+ei+0.020:.4f}) {{{vi:.3f}}};"
            )
            lbl_b_lines.append(
                rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north, inner sep=0.6pt] at (axis cs:{i},{max(vo-eo-0.020,0.06):.4f}) {{{vo:.3f}}};"
            )
    lbl_block = "\n".join(lbl_b_lines)

    tex = _preamble(H) + rf"""
% ==================== UNIFIED LEGEND & PANEL TITLES ====================
\node[paneltitle] at (2.0, 58.8) {{\ntag{{a}}$w_{{\mathbf{{0}}}}\neq 1$ ($e_{{\mathrm{{var}}}},\,B_{{\mathrm{{norm}}}}$)}};
\node[paneltitle] at (85.0, 58.8) {{\ntag{{b}}$w_{{\mathbf{{0}}}}\equiv 1$ (Panel B, $e_{{\mathrm{{var}}}}$)}};
\node[keytxt] at (88.3, 54.8) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkBlue,line width=0.85pt] (0,0)--(3.8mm,0);\fill[inkBlue,draw=white,line width=0.25pt] (1.9mm,0) circle[radius=0.72mm];}} Int ($\nu=0.04,\sigma=0.15$)\hspace{{9.0mm}}%
  \tikz[baseline=-0.35ex]{{\draw[inkRust,dashed,line width=0.85pt] (0,0)--(3.8mm,0);\draw[inkRust,fill=white,line width=0.85pt] (1.9mm,0) ++(-0.62mm,-0.62mm) rectangle +(1.24mm,1.24mm);}} Bnd ($\nu=0.02,\sigma=0.20$)%
}};

% ==================== PANEL a (synced dual-track) ====================
% Upper synced track: variance error e_var
\begin{{axis}}[
  jcpopen,
  at={{(13.8mm,27.8mm)}}, anchor=south west, width=61.6mm, height=23.2mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=4.55,
  ymin=0.19, ymax=0.65,
  ytick={{0.2,0.4,0.6}},
  xtick={{0,1,2,3,4}},
  xticklabels=\empty,
  x tick style={{draw=none}},
  ylabel={{$e_{{\mathrm{{var}}}}$}},
  error bars/error bar style={{black!78, line width=0.45pt}},
  error bars/error mark options={{rotate=90, mark size=1.2pt, line width=0.45pt}},
]
  \fill[inkBlue, fill opacity=0.055, draw=none] (axis cs:2.5,0.19) rectangle (axis cs:4.55,0.65);
  \draw[black!20, densely dotted, line width=0.42pt] (axis cs:2.5,0.19) -- (axis cs:2.5,0.65);
{stems_a_top}
  \addplot[inkBlue, draw opacity=0.88, line width=1.00pt, forget plot] table[x=x, y=ev_id]{{data/fig2a.dat}};
  \addplot[inkRust, dashed, draw opacity=0.88, line width=1.00pt, forget plot] table[x=x, y=ev_od]{{data/fig2a.dat}};
  \addplot[only marks, mark=*, mark size=1.95pt,
           mark options={{fill=inkBlue, draw=white, line width=0.35pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=ev_id, y error=ev_id_s]{{data/fig2a.dat}};
  \addplot[only marks, mark=square*, mark size=1.80pt,
           mark options={{fill=white, draw=inkRust, line width=0.90pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=ev_od, y error=ev_od_s]{{data/fig2a.dat}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:0,{ev_od[0]+ev_od_s[0]+0.022:.4f}) {{{ev_od[0]:.3f}}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north, inner sep=0.6pt] at (axis cs:0,{ev_id[0]-ev_id_s[0]-0.022:.4f}) {{{ev_id[0]:.3f}}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:4,{ev_od[4]+ev_od_s[4]+0.022:.4f}) {{{ev_od[4]:.3f}}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north, inner sep=0.6pt] at (axis cs:4,{ev_id[4]-ev_id_s[4]-0.022:.4f}) {{{ev_id[4]:.3f}}};
\end{{axis}}

% Lower synced track: radial bias B_norm with honest 3-seed SD
\begin{{axis}}[
  jcpopen,
  at={{(13.8mm,9.2mm)}}, anchor=south west, width=61.6mm, height=16.2mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=4.55,
  ymin=-0.30, ymax=0.075,
  ytick={{-0.24,-0.12,0.00}},
  yticklabels={{$-0.24$,$-0.12$,$0.00$}},
  xtick={{0,1,2,3,4}},
  xticklabels={{Unif,RAD,Unsig.,Signed,S+Eng}},
  xticklabel style={{font=\fontsize{{6.2}}{{6.7}}\selectfont, text=black, align=center}},
  ylabel={{$B_{{\mathrm{{norm}}}}$}},
  error bars/error bar style={{black!78, line width=0.45pt}},
  error bars/error mark options={{rotate=90, mark size=1.1pt, line width=0.45pt}},
]
  \fill[inkBlue, fill opacity=0.055, draw=none] (axis cs:2.5,-0.30) rectangle (axis cs:4.55,0.075);
  \draw[black!20, densely dotted, line width=0.42pt] (axis cs:2.5,-0.30) -- (axis cs:2.5,0.075);
  \draw[inkMid, densely dotted, line width=0.55pt] (axis cs:-0.55,0) -- (axis cs:4.55,0);
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, inner sep=0.4pt]
    at (axis cs:0.95,0.010) {{$B_{{\mathrm{{norm}}}}=0$}};
{stems_a_bot}
  \addplot[inkBlue, draw opacity=0.88, line width=1.00pt, forget plot] table[x=x, y=bn_id]{{data/fig2a.dat}};
  \addplot[inkRust, dashed, draw opacity=0.88, line width=1.00pt, forget plot] table[x=x, y=bn_od]{{data/fig2a.dat}};
  \addplot[only marks, mark=*, mark size=1.75pt,
           mark options={{fill=inkBlue, draw=white, line width=0.32pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=bn_id, y error=bn_id_s]{{data/fig2a.dat}};
  \addplot[only marks, mark=square*, mark size=1.60pt,
           mark options={{fill=white, draw=inkRust, line width=0.90pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=bn_od, y error=bn_od_s]{{data/fig2a.dat}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.4pt]
    at (axis cs:0,{bn_id[0]+bn_id_s[0]+0.018:.4f}) {{$-{abs(bn_id[0]):.3f}$}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north, inner sep=0.4pt]
    at (axis cs:0,{bn_od[0]-bn_od_s[0]-0.016:.4f}) {{$-{abs(bn_od[0]):.3f}$}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, inner sep=0.4pt]
    at (axis cs:4,{max(bn_id[4]+bn_id_s[4]+0.022, 0.014):.4f}) {{$-{abs(bn_id[4]):.3f}$}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north, inner sep=0.4pt]
    at (axis cs:4,{bn_od[4]-bn_od_s[4]-0.018:.4f}) {{$-{abs(bn_od[4]):.3f}$}};
\end{{axis}}

% ==================== PANEL b (paired vertical dumbbell chart) ====================
\begin{{axis}}[
  jcpbar,
  at={{(95.0mm,9.2mm)}}, anchor=south west, width=67.4mm, height=41.8mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=6.55,
  ymin=0.19, ymax=0.65,
  ytick={{0.2,0.3,0.4,0.5,0.6}},
  xtick={{0,1,2,3,4,5,6}},
  xticklabels={{Unif,RBA,RAD,SA-P,Unsig.,Signed,S+Eng}},
  xticklabel style={{font=\fontsize{{6.2}}{{6.7}}\selectfont, text=black, align=center}},
  ylabel={{$e_{{\mathrm{{var}}}}$}},
  error bars/error bar style={{black!78, line width=0.45pt}},
  error bars/error mark options={{rotate=90, mark size=1.2pt, line width=0.45pt}},
]
  \fill[inkBlue, fill opacity=0.055, draw=none] (axis cs:4.5,0.19) rectangle (axis cs:6.55,0.65);
  \draw[black!20, densely dotted, line width=0.42pt] (axis cs:4.5,0.19) -- (axis cs:4.5,0.65);
{stems_b}
  \addplot[inkBlue, draw opacity=0.88, line width=1.00pt, forget plot] table[x=x, y=ev_id]{{data/fig2b.dat}};
  \addplot[inkRust, dashed, draw opacity=0.88, line width=1.00pt, forget plot] table[x=x, y=ev_od]{{data/fig2b.dat}};
  \addplot[only marks, mark=*, mark size=2.05pt,
           mark options={{fill=inkBlue, draw=white, line width=0.35pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=ev_id, y error=ev_id_s]{{data/fig2b.dat}};
  \addplot[only marks, mark=square*, mark size=1.90pt,
           mark options={{fill=white, draw=inkRust, line width=0.90pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=ev_od, y error=ev_od_s]{{data/fig2b.dat}};
{lbl_block}
\end{{axis}}
""" + _FOOTER
    (OUT_DIR / "fig2_burgers_radial_contraction.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 3: DWR back-reaction & 3-seed Burgers Panel B DWR (165.1 x 64.0 mm)
# ---------------------------------------------------------------------------
def build_fig3() -> None:
    H = 61.5
    e12 = _load_json("e12_dwr_3way_decomposition.json")
    s16 = _load_json("summary_s16_multiseed_dwr_alg1.json")

    cases = [
        ("burgers", "Kt3_P2_J55", "Q_st"),
        ("burgers", "Kt5_P1_J16", "Q_st"),
        ("burgers", "Kt5_P1_J16", "Q_T"),
        ("burgers", "Kt5_P2_J136", "Q_loc"),
        ("allen_cahn", "Kt3_P2_J55", "Q_st"),
        ("allen_cahn", "Kt3_P2_J55", "Q_T"),
        ("allen_cahn", "Kt5_P2_J136", "Q_T"),
        ("allen_cahn", "Kt5_P2_J136", "Q_loc"),
    ]
    i_dir = [e12["part_a_truncation_shells"][eq][cfg][q]["I_eff_direct"] for eq, cfg, q in cases]
    i_fb = [e12["part_a_truncation_shells"][eq][cfg][q]["I_eff_with_fb"] for eq, cfg, q in cases]
    write_pgfplots_dat(DATA_DIR / "fig3a.dat", {
        "x": list(range(len(cases))), "i_dir": i_dir, "i_fb": i_fb,
    })

    dwr = s16["part_s16a_burgers_dwr_3seed"]
    entries = [
        ("ID_nu0.04_sig0.15", "uniform", "Q_st"),
        ("ID_nu0.04_sig0.15", "signed_comp_energy", "Q_st"),
        ("ID_nu0.04_sig0.15", "signed_comp_energy", "Q_T"),
        ("ID_nu0.04_sig0.15", "signed_comp_energy", "Q_loc"),
        ("OOD_nu0.02_sig0.20", "uniform", "Q_st"),
        ("OOD_nu0.02_sig0.20", "signed_comp_energy", "Q_st"),
        ("OOD_nu0.02_sig0.20", "signed_comp_energy", "Q_T"),
        ("OOD_nu0.02_sig0.20", "signed_comp_energy", "Q_loc"),
    ]
    i1 = [dwr[r][s][q]["summary"]["I_NN_1"]["mean"] for r, s, q in entries]
    i2 = [dwr[r][s][q]["summary"]["I_NN_2"]["mean"] for r, s, q in entries]
    i2_s = [dwr[r][s][q]["summary"]["I_NN_2"]["std"] for r, s, q in entries]
    ikt = [dwr[r][s][q]["summary"]["I_Kt"]["mean"] for r, s, q in entries]
    ikt_s = [dwr[r][s][q]["summary"]["I_Kt"]["std"] for r, s, q in entries]
    write_pgfplots_dat(DATA_DIR / "fig3b.dat", {
        "x": list(range(len(entries))), "i1": i1, "i2": i2, "i2_s": i2_s, "ikt": ikt, "ikt_s": ikt_s,
    })

    # Panel (a) vertical dumbbell contraction arrows in inkRust (matching Fig 1 eta_S^fb)
    arrows_a = []
    for idx, (vd, vf) in enumerate(zip(i_dir, i_fb)):
        diff = vf - vd
        if abs(diff) > 0.18:
            tip = vf - 0.10 if diff > 0 else vf + 0.10
            arrows_a.append(
                rf"  \draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, inkRust, line width=0.85pt] (axis cs:{idx},{vd:.5f}) -- (axis cs:{idx},{tip:.5f});"
            )
    arrows_a_block = "\n".join(arrows_a)

    # Direct numeric callouts on the 4 large-shift cases in Panel (a)
    ann_a = []
    for idx, y_d, a_d, y_f, a_f in [
        (1, 1.74, "south", 0.72, "north"),
        (2, 3.14, "south", 0.68, "north"),
        (5, -1.82, "north", 1.56, "south"),
        (6, -0.56, "north", 1.34, "south"),
    ]:
        vd, vf = i_dir[idx], i_fb[idx]
        lbl_d = f"$-{abs(vd):.2f}$" if vd < 0 else f"{vd:.2f}"
        ann_a.append(
            rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor={a_d}, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.4pt] at (axis cs:{idx},{y_d:.2f}) {{{lbl_d}}};"
        )
        ann_a.append(
            rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor={a_f}, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.4pt] at (axis cs:{idx},{y_f:.2f}) {{{vf:.2f}}};"
        )
    ann_a_block = "\n".join(ann_a)

    # Panel (b) stems + negative I_NN^(1) sign-flip markers in inkRust
    stems_b = []
    neg_marks_b = []
    pos_marks_b = []
    for idx, (v1, v2, vk) in enumerate(zip(i1, i2, ikt)):
        c1 = "inkRust" if v1 < 0 else "inkMid!55"
        lw1 = "1.05pt" if v1 < 0 else "0.80pt"
        stems_b.append(rf"  \draw[{c1}, line width={lw1}] (axis cs:{idx-0.22:.2f},0) -- (axis cs:{idx-0.22:.2f},{v1:.5f});")
        stems_b.append(rf"  \draw[inkBlue, line width=1.22pt] (axis cs:{idx:.2f},0) -- (axis cs:{idx:.2f},{v2:.5f});")
        stems_b.append(rf"  \draw[inkDark!52, line width=0.80pt] (axis cs:{idx+0.22:.2f},0) -- (axis cs:{idx+0.22:.2f},{vk:.5f});")
        if v1 < 0:
            neg_marks_b.append(rf"({idx-0.22:.2f},{v1:.5f})")
        else:
            pos_marks_b.append(rf"({idx-0.22:.2f},{v1:.5f})")
    pos_coords = " ".join(pos_marks_b)
    neg_coords = " ".join(neg_marks_b)
    stems_b_block = "\n".join(stems_b)

    ann_b = []
    for idx, v in enumerate(i1):
        if v < -0.3:
            vy = -5.00 if v < -4.0 else v - 0.16
            ann_b.append(
                rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north, fill=white, fill opacity=0.90, text opacity=1, inner sep=0.4pt] at (axis cs:{idx-0.22:.2f},{vy:.3f}) {{$-{abs(v):.2f}$}};"
            )
    for idx, (v, s) in enumerate(zip(i2, i2_s)):
        vy = max(v + s, 1.10) + 0.14
        ann_b.append(
            rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.4pt] at (axis cs:{idx:.2f},{vy:.3f}) {{{v:.2f}}};"
        )
    ann_b_block = "\n".join(ann_b)

    tex = _preamble(H) + rf"""
% ==================== PANEL a ====================
\node[paneltitle] at (2.0, 58.9) {{\ntag{{a}}$I_{{\mathrm{{dir}}}}\!\mapsto\!I_{{\mathrm{{fb}}}}$}};
\node[keytxt] at (41.0, 53.6) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkMid,fill=white,line width=0.95pt] (0,0) circle[radius=0.80mm];}} $I_{{\mathrm{{dir}}}}$\hspace{{1.6mm}}%
  \tikz[baseline=-0.35ex]{{\draw[-{{Stealth[length=1.4mm,width=0.95mm]}},inkRust,line width=0.85pt] (0,0)--(3.2mm,0);}}\hspace{{1.6mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkBlue,draw=white,line width=0.35pt] (0,0) circle[radius=0.85mm];}} $I_{{\mathrm{{fb}}}}$\hspace{{3.0mm}}%
  \tikz[baseline=-0.4ex]{{\fill[black!10,draw=black!25,line width=0.25pt] (0,0) rectangle (2.8mm,1.8mm);\draw[inkMid,dashed,line width=0.6pt] (0,0.9mm)--(2.8mm,0.9mm);}} $I=1\pm 0.1$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(10.5mm,12.6mm)}}, anchor=south west, width=67.5mm, height=37.2mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=7.55,
  ymin=-2.25, ymax=3.55,
  ytick={{-2,-1,0,1,2,3}},
  xtick={{0,1,2,3,4,5,6,7}},
  xticklabels={{{{(3,2)\\$Q_{{\mathrm{{st}}}}$}},{{(5,1)\\$Q_{{\mathrm{{st}}}}$}},{{(5,1)\\$Q_T$}},{{(5,2)\\$Q_{{\mathrm{{loc}}}}$}},{{(3,2)\\$Q_{{\mathrm{{st}}}}$}},{{(3,2)\\$Q_T$}},{{(5,2)\\$Q_T$}},{{(5,2)\\$Q_{{\mathrm{{loc}}}}$}}}},
  xticklabel style={{font=\fontsize{{6.1}}{{6.6}}\selectfont, text=black, align=center}},
  ylabel={{$I$}},
]
  \fill[black, fill opacity=0.08] (axis cs:-0.55,0.9) rectangle (axis cs:7.55,1.1);
  \draw[black!22, line width=0.25pt] (axis cs:-0.55,0.9) -- (axis cs:7.55,0.9);
  \draw[black!22, line width=0.25pt] (axis cs:-0.55,1.1) -- (axis cs:7.55,1.1);
  \draw[inkLight, densely dotted, line width=0.55pt] (axis cs:-0.55,0) -- (axis cs:7.55,0);
  \draw[inkMid, dashed, line width=0.70pt] (axis cs:-0.55,1) -- (axis cs:7.55,1);
  \draw[black!35, dashed, line width=0.50pt] (axis cs:3.5,-2.25) -- (axis cs:3.5,3.55);
{arrows_a_block}
  \addplot[only marks, mark=*, mark size=2.25pt, mark options={{fill=white, draw=inkMid, line width=0.95pt}}]
    table[x=x, y=i_dir]{{data/fig3a.dat}};
  \addplot[only marks, mark=*, mark size=1.75pt, mark options={{fill=inkBlue, draw=white, line width=0.35pt}}]
    table[x=x, y=i_fb]{{data/fig3a.dat}};
{ann_a_block}
\end{{axis}}
\draw[black!55, line width=0.45pt] (15.08, 6.3) -- (15.08, 5.5) -- (40.08, 5.5) -- (40.08, 6.3);
\draw[black!55, line width=0.45pt] (48.42, 6.3) -- (48.42, 5.5) -- (73.42, 5.5) -- (73.42, 6.3);
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (27.58, 3.1) {{Burgers}};
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (60.92, 3.1) {{Allen--Cahn}};

% ==================== PANEL b ====================
\node[paneltitle] at (85.0, 58.9) {{\ntag{{b}}Panel B ($3$-seed): $I_{{\mathrm{{NN}}}}^{{(1,2)}},\;I_{{K_t}}$}};
\node[keytxt] at (125.0, 53.6) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkMid,fill=white,line width=0.85pt] (0,0) circle[radius=0.65mm];}}\thinspace/\thinspace\tikz[baseline=-0.35ex]{{\draw[inkRust,fill=white,line width=0.85pt] (0,0) circle[radius=0.65mm];}} $I_{{\mathrm{{NN}}}}^{{(1)}}$\hspace{{2.2mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkBlue,draw=white,line width=0.25pt] (-0.65mm,-0.65mm) rectangle (0.65mm,0.65mm);}} $I_{{\mathrm{{NN}}}}^{{(2)}}$\hspace{{2.2mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkDark,draw=white,line width=0.25pt] (0,0.88mm)--(-0.85mm,-0.62mm)--(0.85mm,-0.62mm)--cycle;}} $I_{{K_t}}$\hspace{{2.2mm}}%
  \tikz[baseline=-0.4ex]{{\fill[black!10,draw=black!25,line width=0.25pt] (0,0) rectangle (2.8mm,1.8mm);\draw[inkMid,dashed,line width=0.6pt] (0,0.9mm)--(2.8mm,0.9mm);}} $I=1\pm 0.1$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(94.2mm,12.6mm)}}, anchor=south west, width=68.5mm, height=37.2mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=7.55,
  ymin=-5.70, ymax=2.65,
  ytick={{-5,-4,-3,-2,-1,0,1,2}},
  xtick={{0,1,2,3,4,5,6,7}},
  xticklabels={{Unif\\$Q_{{\mathrm{{st}}}}$,S+Eng\\$Q_{{\mathrm{{st}}}}$,S+Eng\\$Q_T$,S+Eng\\$Q_{{\mathrm{{loc}}}}$,Unif\\$Q_{{\mathrm{{st}}}}$,S+Eng\\$Q_{{\mathrm{{st}}}}$,S+Eng\\$Q_T$,S+Eng\\$Q_{{\mathrm{{loc}}}}$}},
  xticklabel style={{font=\fontsize{{6.1}}{{6.6}}\selectfont, text=black, align=center}},
  ylabel={{$I$}},
  error bars/error bar style={{black!75, line width=0.45pt}},
  error bars/error mark options={{rotate=90, mark size=1.0pt, line width=0.45pt}},
]
  \fill[black, fill opacity=0.08] (axis cs:-0.55,0.9) rectangle (axis cs:7.55,1.1);
  \draw[black!22, line width=0.25pt] (axis cs:-0.55,0.9) -- (axis cs:7.55,0.9);
  \draw[black!22, line width=0.25pt] (axis cs:-0.55,1.1) -- (axis cs:7.55,1.1);
  \draw[inkLight, densely dotted, line width=0.55pt] (axis cs:-0.55,0) -- (axis cs:7.55,0);
  \draw[inkMid, dashed, line width=0.70pt] (axis cs:-0.55,1) -- (axis cs:7.55,1);
  \draw[black!35, dashed, line width=0.50pt] (axis cs:3.5,-5.70) -- (axis cs:3.5,2.65);
{stems_b_block}
  \addplot[only marks, mark=*, mark size=1.8pt, mark options={{fill=white, draw=inkMid, line width=0.85pt}}]
    coordinates {{{pos_coords}}};
  \addplot[only marks, mark=*, mark size=1.95pt, mark options={{fill=white, draw=inkRust, line width=0.95pt}}]
    coordinates {{{neg_coords}}};
  \addplot[only marks, mark=square*, mark size=1.85pt, mark options={{fill=inkBlue, draw=white, line width=0.35pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=i2, y error=i2_s]{{data/fig3b.dat}};
  \addplot[only marks, mark=triangle*, mark size=2.35pt, mark options={{fill=inkDark, draw=white, line width=0.45pt}}]
    table[x expr=\thisrow{{x}}+0.22, y=ikt]{{data/fig3b.dat}};
{ann_b_block}
\end{{axis}}
\draw[black!55, line width=0.45pt] (98.85, 6.3) -- (98.85, 5.5) -- (124.22, 5.5) -- (124.22, 6.3);
\draw[black!55, line width=0.45pt] (132.68, 6.3) -- (132.68, 5.5) -- (158.05, 5.5) -- (158.05, 6.3);
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (111.54, 3.1) {{Int}};
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (145.36, 3.1) {{Bnd}};
""" + _FOOTER
    (OUT_DIR / "fig3_dwr_3way_audit.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 4: Allen-Cahn Pareto frontier & 64x64 effectivities (165.1 x 63.0 mm)
# ---------------------------------------------------------------------------
def build_fig4() -> None:
    H = 60.5
    m3 = _load_json("summary_milestone3_adaptive_ouu.json")
    s13 = _load_json("summary_s13_multiseed_ouu_dwr.json")
    s16 = _load_json("summary_s16_multiseed_dwr_alg1.json")

    p3a = m3["part_3a_allencahn_adaptive_kt_p"]["configs"]
    t51 = p3a["Kt5_P1_J16"]["train_s_mean"]
    t32 = p3a["Kt3_P2_J55"]["train_s_mean"]
    t52 = p3a["Kt5_P2_J136"]["train_s_mean"]
    i51 = p3a["Kt5_P1_J16"]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"]
    b51 = p3a["Kt5_P1_J16"]["regimes"]["OOD_eps0.08_sig0.25"]["summary"]["rel_err_Q_st"]["mean"]
    i32 = p3a["Kt3_P2_J55"]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"]
    b32 = p3a["Kt3_P2_J55"]["regimes"]["OOD_eps0.08_sig0.25"]["summary"]["rel_err_Q_st"]["mean"]
    i52 = p3a["Kt5_P2_J136"]["regimes"]["ID_eps0.08_sig0.12"]["summary"]["rel_err_Q_st"]["mean"]
    b52 = p3a["Kt5_P2_J136"]["regimes"]["OOD_eps0.08_sig0.25"]["summary"]["rel_err_Q_st"]["mean"]
    speed_ratio = t52 / t51

    ac13 = s13["part_s13a_dwr_3seed"]["regimes"]
    ac16 = s16["part_s16b_ac_32_dwr_3seed"]
    bars = [
        (ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["std"], "inkBlue", "inkBlue!80", "inkBlue", "white", "0.35pt", "*", "2.25pt"),
        (ac16["Int_eps0.08_sig0.15"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac16["Int_eps0.08_sig0.15"]["Q_st"]["summary"]["I_Kt"]["std"], "inkBlue", "inkBlue!80", "inkBlue", "white", "0.35pt", "*", "2.25pt"),
        (ac13["Int_eps0.08_sig0.15"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac13["Int_eps0.08_sig0.15"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["std"], "inkBlue", "inkBlue!80", "inkBlue", "white", "0.35pt", "*", "2.25pt"),
        (ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["std"], "inkBlue", "inkBlue!45", "white", "inkBlue", "0.90pt", "*", "2.25pt"),
        (ac16["Bnd_eps0.04_sig0.25"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac16["Bnd_eps0.04_sig0.25"]["Q_st"]["summary"]["I_Kt"]["std"], "inkBlue", "inkBlue!45", "white", "inkBlue", "0.90pt", "*", "2.25pt"),
        (ac13["Bnd_eps0.04_sig0.25"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac13["Bnd_eps0.04_sig0.25"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["std"], "inkBlue", "inkBlue!45", "white", "inkBlue", "0.90pt", "*", "2.25pt"),
        (ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["mean"],
         ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["std"], "inkDark", "inkDark!80", "inkDark", "white", "0.35pt", "square*", "2.1pt"),
        (ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["mean"],
         ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["std"], "inkDark", "inkDark!45", "white", "inkDark", "0.90pt", "square*", "2.1pt"),
    ]

    bar_plots = []
    for idx, (v, e, _col, scol, mfill, mdraw, mlw, mk, ms) in enumerate(bars):
        bar_plots.append(
            rf"  \draw[{scol}, line width=1.15pt] (axis cs:{idx},1.0) -- (axis cs:{idx},{v:.6f});"
        )
        bar_plots.append(
            rf"  \addplot[only marks, mark={mk}, mark size={ms}, mark options={{fill={mfill}, draw={mdraw}, line width={mlw}}}, error bars/.cd, y dir=both, y explicit] coordinates {{({idx},{v:.6f}) +- (0,{e:.6f})}};"
        )
        if v >= 1.0:
            bar_plots.append(
                rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.45pt] at (axis cs:{idx},{v+e+0.011:.4f}) {{{v:.3f}}};"
            )
        else:
            bar_plots.append(
                rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.45pt] at (axis cs:{idx},{v-e-0.011:.4f}) {{{v:.3f}}};"
            )
    bar_block = "\n".join(bar_plots)

    tex = _preamble(H) + rf"""
% ==================== PANEL a ====================
\node[paneltitle] at (2.0, 57.9) {{\ntag{{a}}Pareto ($t_{{\mathrm{{train}}}}$ vs.\ $\mathrm{{Err}}(Q_{{\mathrm{{st}}}})$)}};
\node[keytxt] at (42.2, 53.2) {{%
  \tikz[baseline=-0.4ex]{{\fill[inkBlue,draw=white,line width=0.25pt] (0,0) circle[radius=0.85mm];}} $(5,1)$\hspace{{2.2mm}}%
  \tikz[baseline=-0.4ex]{{\fill[inkMid,draw=white,line width=0.25pt] (-0.75mm,-0.75mm) rectangle (0.75mm,0.75mm);}} $(3,2)$\hspace{{2.2mm}}%
  \tikz[baseline=-0.4ex]{{\fill[inkDark,draw=white,line width=0.25pt] (0,0.85mm)--(-0.85mm,-0.65mm)--(0.85mm,-0.65mm)--cycle;}} $(5,2)$\hspace{{2.0mm}}%
  \tikz[baseline=-0.4ex]{{\draw[black!35,line width=0.45pt] (0,-0.4mm)--(0,1.8mm);}}\hspace{{2.0mm}}%
  \tikz[baseline=-0.4ex]{{\fill[black!75] (0,0) circle[radius=0.72mm];}} Int\hspace{{2.0mm}}%
  \tikz[baseline=-0.4ex]{{\draw[black!75,fill=white,line width=0.65pt] (0,0) circle[radius=0.72mm];}} Bnd%
}};

\begin{{axis}}[
  jcpopen,
  at={{(11.8mm,9.8mm)}}, anchor=south west, width=65.5mm, height=39.6mm,
  ymode=log,
  xmin=8, xmax=268,
  ymin=0.018, ymax=0.162,
  xtick={{50,100,150,200,250}},
  ytick={{0.02,0.03,0.05,0.10,0.15}},
  yticklabels={{0.02,0.03,0.05,0.10,0.15}},
  xlabel={{$t_{{\mathrm{{train}}}}$ (s)}},
  ylabel={{$\mathrm{{Err}}(Q_{{\mathrm{{st}}}})$}},
]
  % True Pareto-dominance region strictly dominated by Int (5,1)
  \fill[inkBlue, fill opacity=0.045, draw=none] (axis cs:{t51:.2f},{i51:.5f}) rectangle (axis cs:268,0.162);
  \draw[inkBlue!60, dashed, line width=0.58pt] (axis cs:{t51:.2f},{i51:.5f}) -- (axis cs:268,{i51:.5f});
  \draw[inkBlue!60, dashed, line width=0.58pt] (axis cs:{t51:.2f},{i51:.5f}) -- (axis cs:{t51:.2f},0.162);
  % Vertical plumb-line dotted connectors at exact unjittered means
  \draw[inkBlue, densely dotted, line width=0.80pt] (axis cs:{t51:.2f},{i51:.5f}) -- (axis cs:{t51:.2f},{b51:.5f});
  \draw[inkMid,  densely dotted, line width=0.80pt] (axis cs:{t32:.2f},{i32:.5f}) -- (axis cs:{t32:.2f},{b32:.5f});
  \draw[inkDark, densely dotted, line width=0.80pt] (axis cs:{t52:.2f},{i52:.5f}) -- (axis cs:{t52:.2f},{b52:.5f});

  % Focal open highlight ring around Pareto-optimal Int (5,1)
  \addplot[only marks, mark=o, mark size=2.85pt, mark options={{draw=inkBlue!55, line width=0.55pt}}]
    coordinates {{({t51:.2f},{i51:.5f})}};

  % Markers: Int (filled), Bnd (white-filled thick edge) at exact t_train
  \addplot[only marks, mark=*, mark size=1.90pt, mark options={{fill=inkBlue, draw=white, line width=0.35pt}}]
    coordinates {{({t51:.2f},{i51:.5f})}};
  \addplot[only marks, mark=*, mark size=1.90pt, mark options={{fill=white, draw=inkBlue, line width=0.95pt}}]
    coordinates {{({t51:.2f},{b51:.5f})}};

  \addplot[only marks, mark=square*, mark size=1.85pt, mark options={{fill=inkMid, draw=white, line width=0.35pt}}]
    coordinates {{({t32:.2f},{i32:.5f})}};
  \addplot[only marks, mark=square*, mark size=1.85pt, mark options={{fill=white, draw=inkMid, line width=0.95pt}}]
    coordinates {{({t32:.2f},{b32:.5f})}};

  \addplot[only marks, mark=triangle*, mark size=2.3pt, mark options={{fill=inkDark, draw=white, line width=0.35pt}}]
    coordinates {{({t52:.2f},{i52:.5f})}};
  \addplot[only marks, mark=triangle*, mark size=2.3pt, mark options={{fill=white, draw=inkDark, line width=0.95pt}}]
    coordinates {{({t52:.2f},{b52:.5f})}};

  % Direct pure-math config labels (no enclosing box, pure black)
  \node[font=\fontsize{{6.2}}{{6.6}}\selectfont\bfseries, text=black, anchor=west]
    at (axis cs:{t51+7.5:.2f},0.0290) {{$(5,1),\;J=16$}};
  \node[font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black, anchor=west]
    at (axis cs:{t32+7.5:.2f},0.1290) {{$(3,2),\;J=55$}};
  \node[font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black, anchor=east]
    at (axis cs:{t52-7.5:.2f},0.0407) {{$(5,2),\;J=136$}};

  % Open-canvas horizontal speedup dimension arrow landing directly on Pareto vertical ray
  \draw[{{Stealth[length=1.7mm,width=1.1mm]}}-{{Stealth[length=1.7mm,width=1.1mm]}}, inkBlue, line width=0.78pt]
    (axis cs:{t51:.2f},0.072) -- (axis cs:{t52:.2f},0.072)
    node[midway, fill=white, inner sep=1.1pt, font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black]
    {{${speed_ratio:.1f}\times$}};
  \draw[inkBlue, densely dotted, line width=0.48pt]
    (axis cs:{t52:.2f},{i52+0.0035:.5f}) -- (axis cs:{t52:.2f},0.077);

  % Pareto optimality corner cue
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south west, inner sep=0.5pt]
    at (axis cs:13.0,0.0192) {{$\swarrow\;\mathrm{{Pareto}}$}};
\end{{axis}}

% ==================== PANEL b (diverging-from-unity metrology plot) ====================
\node[paneltitle] at (85.0, 57.9) {{\ntag{{b}}$N_x=N_t=64$ ($I_{{K_t}},\;I_P$)}};
\node[keytxt] at (126.5, 53.2) {{%
  \tikz[baseline=-0.35ex]{{\fill[inkBlue,draw=white,line width=0.25pt] (0,0) circle[radius=0.78mm];}} Int $I_{{K_t}}$\hspace{{2.0mm}}%
  \tikz[baseline=-0.35ex]{{\draw[inkBlue,fill=white,line width=0.85pt] (0,0) circle[radius=0.72mm];}} Bnd $I_{{K_t}}$\hspace{{2.0mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkDark,draw=white,line width=0.25pt] (-0.70mm,-0.70mm) rectangle (0.70mm,0.70mm);}} Int $I_P$\hspace{{2.0mm}}%
  \tikz[baseline=-0.35ex]{{\draw[inkDark,fill=white,line width=0.85pt] (-0.65mm,-0.65mm) rectangle (0.65mm,0.65mm);}} Bnd $I_P$\hspace{{2.0mm}}%
  \tikz[baseline=-0.4ex]{{\fill[black!10,draw=black!25,line width=0.25pt] (0,0) rectangle (2.6mm,1.8mm);\draw[inkMid,dashed,line width=0.6pt] (0,0.9mm)--(2.6mm,0.9mm);}} $I=1\pm 0.1$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(94.2mm,12.6mm)}}, anchor=south west, width=68.5mm, height=36.8mm,
  enlarge x limits=false,
  xmin=-0.65, xmax=7.65,
  ymin=0.85, ymax=1.15,
  ytick={{0.85,0.90,0.95,1.00,1.05,1.10,1.15}},
  yticklabels={{0.85,0.90,0.95,1.00,1.05,1.10,1.15}},
  xtick={{0,1,2,3,4,5,6,7}},
  xticklabels={{{{(5,1)}},{{(3,2)}},{{(5,2)}},{{(5,1)}},{{(3,2)}},{{(5,2)}},{{Int\\(5,1)}},{{Bnd\\(5,1)}}}},
  xticklabel style={{font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, align=center}},
  ylabel={{$I\;(Q_{{\mathrm{{st}}}})$}},
  error bars/error bar style={{black!85, line width=0.52pt}},
  error bars/error mark options={{rotate=90, mark size=1.4pt, line width=0.52pt}},
]
  \fill[black, fill opacity=0.08] (axis cs:-0.65,0.90) rectangle (axis cs:7.65,1.10);
  \draw[black!22, line width=0.25pt] (axis cs:-0.65,0.90) -- (axis cs:7.65,0.90);
  \draw[black!22, line width=0.25pt] (axis cs:-0.65,1.10) -- (axis cs:7.65,1.10);
  \draw[inkMid, dashed, line width=0.70pt] (axis cs:-0.65,1.00) -- (axis cs:7.65,1.00);
  \draw[black!35, dashed, line width=0.50pt] (axis cs:5.5,0.85) -- (axis cs:5.5,1.15);
{bar_block}
\end{{axis}}
\draw[black!55, line width=0.45pt] (99.56, 6.3) -- (99.56, 5.5) -- (116.07, 5.5) -- (116.07, 6.3);
\draw[black!55, line width=0.45pt] (124.32, 6.3) -- (124.32, 5.5) -- (140.83, 5.5) -- (140.83, 6.3);
\draw[black!55, line width=0.45pt] (149.08, 6.3) -- (149.08, 5.5) -- (157.34, 5.5) -- (157.34, 6.3);
\node[font=\fontsize{{6.2}}{{6.6}}\selectfont\bfseries, text=black] at (107.82, 3.1) {{Int ($I_{{K_t}}$)}};
\node[font=\fontsize{{6.2}}{{6.6}}\selectfont\bfseries, text=black] at (132.58, 3.1) {{Bnd ($I_{{K_t}}$)}};
\node[font=\fontsize{{6.2}}{{6.6}}\selectfont\bfseries, text=black] at (153.21, 3.1) {{$I_P$}};
""" + _FOOTER
    (OUT_DIR / "fig4_allencahn_work_precision.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 5: OUU dot-stem suboptimality & amortization crossover (165.1 x 63.0 mm)
# ---------------------------------------------------------------------------
def build_fig5() -> None:
    H = 60.5
    s23 = _load_json("summary_s23_ouu_certified_v3.json")
    camps = ["part_d3", "part_d6", "part_joint_8d"]
    m_p1 = [s23[c]["methods"]["pi_wce_p1"]["summary"]["subopt_mean"]["mean"] * 1e3 for c in camps]
    m_p1_s = [s23[c]["methods"]["pi_wce_p1"]["summary"]["subopt_mean"]["std"] * 1e3 for c in camps]
    m_p2 = [s23[c]["methods"]["pi_wce_p2"]["summary"]["subopt_mean"]["mean"] * 1e3 for c in camps]
    m_p2_s = [s23[c]["methods"]["pi_wce_p2"]["summary"]["subopt_mean"]["std"] * 1e3 for c in camps]
    m_sup = [s23[c]["methods"]["supervised_fair_N256"]["summary"]["subopt_mean"]["mean"] * 1e3 for c in camps]
    m_sup_s = [s23[c]["methods"]["supervised_fair_N256"]["summary"]["subopt_mean"]["std"] * 1e3 for c in camps]
    write_pgfplots_dat(DATA_DIR / "fig5a.dat", {
        "x": [0, 1, 2],
        "p1": m_p1, "p1_s": m_p1_s,
        "p2": m_p2, "p2_s": m_p2_s,
        "sup": m_sup, "sup_s": m_sup_s,
    })

    stems_a = []
    lbl_a = []
    for i, (v1, s1, v2, s2, v3, s3) in enumerate(zip(m_p1, m_p1_s, m_p2, m_p2_s, m_sup, m_sup_s)):
        stems_a.append(rf"  \draw[inkLight!75, line width=0.90pt] (axis cs:{i-0.21:.2f},0) -- (axis cs:{i-0.21:.2f},{v1:.5f});")
        stems_a.append(rf"  \draw[inkBlue!85,  line width=1.15pt] (axis cs:{i:.2f},0) -- (axis cs:{i:.2f},{v2:.5f});")
        stems_a.append(rf"  \draw[inkMid!70,   line width=0.90pt] (axis cs:{i+0.21:.2f},0) -- (axis cs:{i+0.21:.2f},{v3:.5f});")
        lbl_a.append(rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, inner sep=0.5pt] at (axis cs:{i-0.21:.2f},{v1+s1+0.14:.3f}) {{{v1:.2f}}};")
        lbl_a.append(rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, inner sep=0.5pt] at (axis cs:{i:.2f},{v2+s2+0.14:.3f}) {{{v2:.2f}}};")
        lbl_a.append(rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, inner sep=0.5pt] at (axis cs:{i+0.21:.2f},{v3+s3+0.14:.3f}) {{{v3:.2f}}};")
    stems_a_block = "\n".join(stems_a)
    lbl_a_block = "\n".join(lbl_a)

    d3 = s23["part_d3"]
    nq = float(d3["n_queries"])
    sup_off = float(d3["methods"]["supervised_fair_N256"]["summary"]["offline_s"]["mean"])
    sup_on = float(d3["methods"]["supervised_fair_N256"]["summary"]["online_s"]["mean"])
    p2_off = float(d3["methods"]["pi_wce_p2"]["summary"]["offline_s"]["mean"])
    p2_on = float(d3["methods"]["pi_wce_p2"]["summary"]["online_s"]["mean"])
    alg1_off = float(d3["full_alg1_offline_s"]["mean"])
    adj_tot = float(d3["adj_total_s"])
    ad_tot = float(d3["ad_total_est_s"])

    sup_sl = sup_on / nq
    p2_sl = p2_on / nq
    adj_sl = adj_tot / nq
    ad_sl = ad_tot / nq

    be_adj = float(d3["methods"]["pi_wce_p2"]["summary"]["be_adj"]["mean"])
    t_be_adj = p2_off + be_adj * p2_sl
    alg1_be_adj = float(d3["full_alg1_be_adj"]["mean"])
    t_be_alg1 = alg1_off + alg1_be_adj * p2_sl
    spd_adj = float(d3["methods"]["pi_wce_p2"]["summary"]["speedup_adj"]["mean"])
    mc_s = float(d3["methods"]["pi_wce_p2"]["summary"]["mc_full_risk_surr_err"]["mean"]) * 100.0
    mc_s_std = float(d3["methods"]["pi_wce_p2"]["summary"]["mc_full_risk_surr_err"]["std"]) * 100.0

    q_max = 75.0
    qs = [0.0, q_max]
    write_pgfplots_dat(DATA_DIR / "fig5b_curves.dat", {
        "q": qs,
        "ad": [q * ad_sl for q in qs],
        "adj": [q * adj_sl for q in qs],
        "alg1": [alg1_off + q * p2_sl for q in qs],
        "p2": [p2_off + q * p2_sl for q in qs],
        "sup": [sup_off + q * sup_sl for q in qs],
    })
    write_closed_band_dat(
        DATA_DIR / "fig5b_win.dat",
        [be_adj, q_max],
        [t_be_adj, p2_off + q_max * p2_sl],
        [t_be_adj, q_max * adj_sl],
    )

    tex = _preamble(H) + rf"""
% ==================== PANEL a (minimalist grouped lollipop) ====================
\node[paneltitle] at (2.0, 57.9) {{\ntag{{a}}OUU $\Delta\mathcal{{R}}$ ($3$-seed)}};
\node[keytxt] at (43.0, 53.3) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkDark,fill=white,line width=0.85pt] (0,0) circle[radius=0.68mm];}} $(5,1)$\hspace{{3.0mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkBlue,draw=white,line width=0.25pt] (-0.65mm,-0.65mm) rectangle (0.65mm,0.65mm);}} $(5,2)$\hspace{{3.0mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkDark,draw=white,line width=0.25pt] (0,0.78mm)--(-0.78mm,-0.58mm)--(0.78mm,-0.58mm)--cycle;}} Sup.\,$N=256$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(11.0mm,10.2mm)}}, anchor=south west, width=66.5mm, height=39.4mm,
  enlarge x limits=false,
  xmin=-0.52, xmax=2.52,
  ymin=0.0, ymax=5.35,
  ytick={{0,1,2,3,4,5}},
  xtick={{0,1,2}},
  xticklabels={{$d_a=3$\\($60$\,q),$d_a=6$\\($20$\,q),Joint $8$D\\($24$\,q)}},
  xticklabel style={{font=\fontsize{{6.3}}{{6.9}}\selectfont, text=black, align=center}},
  ylabel={{$\Delta\mathcal{{R}}\;(\times 10^{{-3}})$}},
  error bars/error bar style={{black!85, line width=0.52pt}},
  error bars/error mark options={{rotate=90, mark size=1.35pt, line width=0.52pt}},
]
  \draw[black!22, densely dotted, line width=0.45pt] (axis cs:0.50,0.0) -- (axis cs:0.50,5.35);
  \draw[black!22, densely dotted, line width=0.45pt] (axis cs:1.50,0.0) -- (axis cs:1.50,5.35);
{stems_a_block}
  \addplot[only marks, mark=*, mark size=2.10pt, mark options={{fill=white, draw=inkDark, line width=0.85pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x expr=\thisrow{{x}}-0.21, y=p1, y error=p1_s]{{data/fig5a.dat}};
  \addplot[only marks, mark=square*, mark size=2.10pt, mark options={{fill=inkBlue, draw=white, line width=0.32pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=p2, y error=p2_s]{{data/fig5a.dat}};
  \addplot[only marks, mark=triangle*, mark size=2.35pt, mark options={{fill=inkDark, draw=white, line width=0.32pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x expr=\thisrow{{x}}+0.21, y=sup, y error=sup_s]{{data/fig5a.dat}};
{lbl_a_block}
\end{{axis}}

% ==================== PANEL b (Exact amortization crossover curves) ====================
\node[paneltitle] at (85.0, 57.9) {{\ntag{{b}}$t_{{\mathrm{{wall}}}}(q)=t_{{\mathrm{{off}}}}+q\,t_{{\mathrm{{on}}}}$ ($d_a=3$, T4)}};

\begin{{axis}}[
  jcpopen,
  at={{(94.8mm,10.2mm)}}, anchor=south west, width=67.8mm, height=42.8mm,
  enlarge x limits=false,
  xmin=0, xmax=76,
  ymin=0, ymax=500,
  xtick={{0,15,30,45,60,75}},
  ytick={{0,100,200,300,400}},
  xlabel={{Queries $q$}},
  ylabel={{$t_{{\mathrm{{wall}}}}(q)\;\mathrm{{(s)}}$}},
]
  % Shaded savings region where PI-WCE (5,2) beats Adj-WCE
  \addplot[fill=inkBlue, fill opacity=0.09, draw=none] table[x=x, y=y]{{data/fig5b_win.dat}} -- cycle;

  % Vertical reference line at benchmark horizon q = 60
  \draw[black!35, dashed, line width=0.50pt] (axis cs:60,0) -- (axis cs:60,485);
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.4pt]
    at (axis cs:60,456) {{$q=60$}};

  % Vertical dotted drop guides & crisp axis ticks to exact break-even q*
  \draw[inkBlue, densely dotted, line width=0.60pt] (axis cs:{be_adj:.3f},0) -- (axis cs:{be_adj:.3f},{t_be_adj:.2f});
  \draw[inkBlue, line width=0.75pt] (axis cs:{be_adj:.3f},0) -- (axis cs:{be_adj:.3f},12);
  \draw[inkDark, densely dotted, line width=0.60pt] (axis cs:{alg1_be_adj:.3f},0) -- (axis cs:{alg1_be_adj:.3f},{t_be_alg1:.2f});
  \draw[inkDark, line width=0.75pt] (axis cs:{alg1_be_adj:.3f},0) -- (axis cs:{alg1_be_adj:.3f},12);

  % Exact linear wall-clock curves
  \addplot[inkMid,  dashed, line width=0.90pt] table[x=q, y=ad]{{data/fig5b_curves.dat}};
  \addplot[inkRust, line width=1.05pt] table[x=q, y=adj]{{data/fig5b_curves.dat}};
  \addplot[inkDark, densely dotted, line width=0.95pt] table[x=q, y=alg1]{{data/fig5b_curves.dat}};
  \addplot[inkBlue, line width=1.30pt] table[x=q, y=p2]{{data/fig5b_curves.dat}};
  \addplot[inkMid,  line width=0.90pt] table[x=q, y=sup]{{data/fig5b_curves.dat}};

  % Dots at q = 60 benchmark slice
  \addplot[only marks, mark=*, mark size=1.45pt, mark options={{fill=inkMid,  draw=white, line width=0.28pt}}] coordinates {{(60,{ad_tot:.2f})}};
  \addplot[only marks, mark=*, mark size=1.45pt, mark options={{fill=inkRust, draw=white, line width=0.28pt}}] coordinates {{(60,{adj_tot:.2f})}};
  \addplot[only marks, mark=*, mark size=1.45pt, mark options={{fill=inkDark, draw=white, line width=0.28pt}}] coordinates {{(60,{alg1_off+60.0*p2_sl:.2f})}};
  \addplot[only marks, mark=*, mark size=1.55pt, mark options={{fill=inkBlue, draw=white, line width=0.28pt}}] coordinates {{(60,{p2_off+p2_on:.2f})}};
  \addplot[only marks, mark=*, mark size=1.45pt, mark options={{fill=inkMid,  draw=white, line width=0.28pt}}] coordinates {{(60,{sup_off+sup_on:.2f})}};

  % Exact geometric crossover intersection markers
  \addplot[only marks, mark=*, mark size=2.30pt, mark options={{fill=inkBlue, draw=white, line width=0.55pt}}]
    coordinates {{({be_adj:.3f},{t_be_adj:.2f})}};
  \addplot[only marks, mark=diamond*, mark size=2.55pt, mark options={{fill=inkDark, draw=white, line width=0.50pt}}]
    coordinates {{({alg1_be_adj:.3f},{t_be_alg1:.2f})}};

  % Direct pure-math curve labels (zero legend box, zero overlap)
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south east, inner sep=0.6pt]
    at (axis cs:53.0,374) {{AD-WCE}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north west, inner sep=0.6pt]
    at (axis cs:23.5,118) {{Adj-WCE}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south west, inner sep=0.6pt]
    at (axis cs:2.0,310) {{Alg.\,1}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north west, inner sep=0.6pt]
    at (axis cs:2.0,220) {{PI-WCE $(5,2)$}};
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=north west, inner sep=0.6pt]
    at (axis cs:26.0,56) {{Sup.\,$N=256$}};

  % Aligned collision-free break-even crossover labels on y = 148
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=east, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.6pt]
    at (axis cs:{be_adj-1.6:.2f},148) {{$q^*_{{\mathrm{{Adj}}}}={be_adj:.1f}$}};
  \node[font=\fontsize{{6.1}}{{6.8}}\selectfont, text=black, anchor=west, align=left, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.6pt]
    at (axis cs:{alg1_be_adj+1.4:.2f},148) {{$q^*_{{\mathrm{{Alg.\,1}}}}$\\$={alg1_be_adj:.1f}$}};

  % Plain math summary in clean upper-left pocket (no vertical bar)
  \node[font=\fontsize{{6.2}}{{7.1}}\selectfont, text=black, align=left, anchor=north west, inner sep=1.0pt]
    at (axis cs:3.0,482) {{${spd_adj:.1f}{{\times}}\;\mathrm{{online\;vs.\;Adj}}$\\$\varepsilon_{{\mathrm{{MC}}}}={mc_s:.2f}\pm{mc_s_std:.2f}\%$}};
\end{{axis}}
""" + _FOOTER
    (OUT_DIR / "fig5_ouu_amortization.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 6: Compressive Peclet gate & interior calibration (165.1 x 58.0 mm)
# ---------------------------------------------------------------------------
def build_fig6() -> None:
    H = 56.0
    s8a = _load_json("summary_s8_activity_gate.json")
    s8b = _load_json("summary_s8_ic_peclet.json")
    s7 = _load_json("summary_s7_strengthening.json")
    s6 = _load_json("summary_s6_strengthening.json")

    r_int = "Int_nu0.05_sig0.10"
    r_bnd = "Bnd_nu0.02_sig0.20"
    gp_int_ic = s8b["part_s8a_burgers_1d_t2"]["gate_profiles_ic_viscous"][r_int]
    gp_bnd_ic = s8b["part_s8a_burgers_1d_t2"]["gate_profiles_ic_viscous"][r_bnd]
    gp_int_sr = s8a["part_s8a_burgers_1d_t2"]["gate_profiles_surr_seed42"][r_int]
    gp_bnd_sr = s8a["part_s8a_burgers_1d_t2"]["gate_profiles_surr_seed42"][r_bnd]

    t = gp_int_ic["t_grid"]
    g_int_ic = gp_int_ic["gate_ratio_mean"]
    g_bnd_ic = gp_bnd_ic["gate_ratio_mean"]
    g_int_sr = gp_int_sr["gate_ratio_mean"]
    g_bnd_sr = gp_bnd_sr["gate_ratio_mean"]

    write_pgfplots_dat(DATA_DIR / "fig6a.dat", {
        "t": t, "bnd_ic": g_bnd_ic, "bnd_sr": g_bnd_sr,
        "int_ic": g_int_ic, "int_sr": g_int_sr,
    })
    write_closed_band_dat(DATA_DIR / "fig6a_band.dat", t, g_bnd_sr, g_bnd_ic)

    # Inline closed ribbon polygon for interior gate collapse (zero extra .dat file)
    idx_sub = list(range(len(t)))
    int_band_poly = " -- ".join(
        [f"(axis cs:{t[i]:.4f},{g_int_sr[i]:.4f})" for i in idx_sub]
        + [f"(axis cs:{t[i]:.4f},{g_int_ic[i]:.4f})" for i in reversed(idx_sub)]
    ) + " -- cycle"
    idx_t1 = int(np.argmin(np.abs(np.array(t) - 1.0)))
    t1_val = float(t[idx_t1])
    y1_lo = float(g_bnd_sr[idx_t1])
    y1_hi = float(g_bnd_ic[idx_t1])

    s6_key = "part_s6a_burgers_2d" if "part_s6a_burgers_2d" in s6 else [k for k in s6 if "2d" in k.lower()][0]
    r_2d_int = "Int_nu0.04_sig0.15"
    cols = {
        "x": [0, 1, 2, 3],
        "unif": [
            s7["part_s7b_burgers_t2"]["schemes"]["uniform"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s7["part_s7b_burgers_t2"]["schemes"]["uniform"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s6[s6_key]["schemes"]["uniform"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s6[s6_key]["schemes"]["uniform"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
        "unif_s": [
            s7["part_s7b_burgers_t2"]["schemes"]["uniform"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["std"],
            s7["part_s7b_burgers_t2"]["schemes"]["uniform"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["std"],
            s6[s6_key]["schemes"]["uniform"]["regimes"][r_2d_int]["summary"]["e_var"]["std"],
            s6[s6_key]["schemes"]["uniform"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["std"],
        ],
        "fixed": [
            s7["part_s7b_burgers_t2"]["schemes"]["signed_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s7["part_s7b_burgers_t2"]["schemes"]["signed_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s6[s6_key]["schemes"]["signed_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s6[s6_key]["schemes"]["signed_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
        "fixed_s": [
            s7["part_s7b_burgers_t2"]["schemes"]["signed_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["std"],
            s7["part_s7b_burgers_t2"]["schemes"]["signed_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["std"],
            s6[s6_key]["schemes"]["signed_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["std"],
            s6[s6_key]["schemes"]["signed_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["std"],
        ],
        "surr": [
            s8a["part_s8a_burgers_1d_t2"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s8a["part_s8a_burgers_1d_t2"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s8a["part_s8b_burgers_2d"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s8a["part_s8b_burgers_2d"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
        "surr_s": [
            s8a["part_s8a_burgers_1d_t2"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["std"],
            s8a["part_s8a_burgers_1d_t2"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["std"],
            s8a["part_s8b_burgers_2d"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["std"],
            s8a["part_s8b_burgers_2d"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["std"],
        ],
        "icpe": [
            s8b["part_s8a_burgers_1d_t2"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s8b["part_s8a_burgers_1d_t2"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s8b["part_s8b_burgers_2d"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s8b["part_s8b_burgers_2d"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
        "icpe_s": [
            s8b["part_s8a_burgers_1d_t2"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["std"],
            s8b["part_s8a_burgers_1d_t2"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["std"],
            s8b["part_s8b_burgers_2d"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["std"],
            s8b["part_s8b_burgers_2d"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["std"],
        ],
    }
    write_pgfplots_dat(DATA_DIR / "fig6b.dat", cols)

    offsets = [-0.27, -0.09, 0.09, 0.27]
    series = ["unif", "fixed", "surr", "icpe"]
    scols = ["inkLight!85", "inkMid!80", "inkDark!72", "inkBlue"]
    stems_b = []
    lbl_b = []
    for i in range(4):
        for off, key, col in zip(offsets, series, scols):
            v = cols[key][i]
            s = cols[key + "_s"][i]
            lw = "1.32pt" if key == "icpe" else "0.85pt"
            stems_b.append(rf"  \draw[{col}, line width={lw}] (axis cs:{i+off:.3f},0) -- (axis cs:{i+off:.3f},{v:.5f});")
            lbl_b.append(rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west, rotate=90, inner sep=0.4pt] at (axis cs:{i+off:.3f},{v+s+0.015:.4f}) {{{v:.2f}}};")
    stems_b_block = "\n".join(stems_b)
    lbl_b_block = "\n".join(lbl_b)

    tex = _preamble(H) + rf"""
% ==================== PANEL a ====================
\node[paneltitle] at (2.0, 53.4) {{\ntag{{a}}$c_{{\mathrm{{eff}}}}(t)/c$ ($T=2$)}};
\node[keytxt] at (42.5, 49.2) {{%
  \tikz[baseline=-0.3ex]{{\draw[black!75,line width=1.05pt] (0,0)--(3.8mm,0);}} IC-anchored\hspace{{5.2mm}}%
  \tikz[baseline=-0.3ex]{{\draw[black!65,dashed,line width=0.90pt] (0,0)--(3.8mm,0);}} Surrogate-gated%
}};

\begin{{axis}}[
  jcpopen,
  at={{(11.4mm,9.2mm)}}, anchor=south west, width=65.2mm, height=36.6mm,
  enlarge x limits=false,
  xmin=0.0, xmax=2.0,
  ymin=-0.02, ymax=1.04,
  xtick={{0.0,0.5,1.0,1.5,2.0}},
  ytick={{0.0,0.2,0.4,0.6,0.8,1.0}},
  xlabel={{$t$}},
  ylabel={{$c_{{\mathrm{{eff}}}}(t)/c$}},
]
  \addplot[fill=inkRust, fill opacity=0.08, draw=none] table[x=x, y=y]{{data/fig6a_band.dat}} -- cycle;
  \fill[inkBlue, fill opacity=0.08, draw=none] {int_band_poly};
  \addplot[inkRust,    line width=1.05pt] table[x=t, y=bnd_ic]{{data/fig6a.dat}};
  \addplot[inkRust!70, dashed, line width=0.90pt] table[x=t, y=bnd_sr]{{data/fig6a.dat}};
  \addplot[inkBlue,    line width=1.05pt] table[x=t, y=int_ic]{{data/fig6a.dat}};
  \addplot[inkBlue!70, dashed, line width=0.90pt] table[x=t, y=int_sr]{{data/fig6a.dat}};

  % Direct regime labels
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south west, inner sep=0.5pt]
    at (axis cs:1.28,0.64) {{Bnd ($\nu=0.02$)}};
  \node[font=\fontsize{{6.1}}{{6.7}}\selectfont, text=black, anchor=south west, align=left, inner sep=0.4pt]
    at (axis cs:0.06,0.07) {{Int\\($\nu=0.05$)}};

  % Double-headed vertical gap arrow at t ~ 1.0 showing surrogate collapse
  \draw[{{Stealth[length=1.4mm,width=0.95mm]}}-{{Stealth[length=1.4mm,width=0.95mm]}}, black!75, line width=0.60pt]
    (axis cs:{t1_val:.3f},{y1_lo+0.015:.4f}) -- (axis cs:{t1_val:.3f},{y1_hi-0.015:.4f});
  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=west, inner sep=0.6pt]
    at (axis cs:1.05,0.34) {{$\mathrm{{Pe}}_{{\mathrm{{surr}}}}(t)\!\downarrow\!0$}};
\end{{axis}}

% ==================== PANEL b (minimalist grouped lollipop with 3-seed SD) ====================
\node[paneltitle] at (85.0, 53.4) {{\ntag{{b}}Diffusive interior ($3$-seed)}};
\node[keytxt] at (127.5, 49.2) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkMid,fill=white,line width=0.85pt] (0,0) circle[radius=0.64mm];}} Unif\hspace{{2.4mm}}%
  \tikz[baseline=-0.35ex]{{\draw[inkDark,fill=white,line width=0.85pt] (-0.56mm,-0.56mm) rectangle (0.56mm,0.56mm);}} Fixed-$c$\hspace{{2.4mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkDark,draw=white,line width=0.25pt] (0,0.74mm)--(0.64mm,0)--(0,-0.74mm)--(-0.64mm,0)--cycle;}} Surr-Gate\hspace{{2.4mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkBlue,draw=white,line width=0.25pt] (0,0.74mm)--(-0.74mm,-0.54mm)--(0.74mm,-0.54mm)--cycle;}} IC-Pe-Gate%
}};

\begin{{axis}}[
  jcpbar,
  at={{(94.6mm,11.4mm)}}, anchor=south west, width=68.0mm, height=34.4mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=3.55,
  ymin=0.0, ymax=0.440,
  ytick={{0.0,0.1,0.2,0.3,0.4}},
  xtick={{0,1,2,3}},
  xticklabels={{$e_{{\mathrm{{var}}}}$,$\mathrm{{Err}}(Q_T)$,$e_{{\mathrm{{var}}}}$,$\mathrm{{Err}}(Q_{{\mathrm{{st}}}})$}},
  xticklabel style={{font=\fontsize{{6.1}}{{6.7}}\selectfont, text=black, align=center}},
  ylabel={{$\mathrm{{Err}}$}},
  error bars/error bar style={{black!75, line width=0.42pt}},
  error bars/error mark options={{rotate=90, mark size=0.9pt, line width=0.42pt}},
]
  \draw[black!18, densely dotted, line width=0.40pt] (axis cs:0.50,0.0) -- (axis cs:0.50,0.440);
  \draw[black!35, dashed, line width=0.50pt] (axis cs:1.50,0.0) -- (axis cs:1.50,0.440);
  \draw[black!18, densely dotted, line width=0.40pt] (axis cs:2.50,0.0) -- (axis cs:2.50,0.440);
{stems_b_block}
  \addplot[only marks, mark=*, mark size=1.90pt, mark options={{fill=white, draw=inkMid, line width=0.85pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x expr=\thisrow{{x}}-0.27, y=unif, y error=unif_s]{{data/fig6b.dat}};
  \addplot[only marks, mark=square*, mark size=1.75pt, mark options={{fill=white, draw=inkDark, line width=0.85pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x expr=\thisrow{{x}}-0.09, y=fixed, y error=fixed_s]{{data/fig6b.dat}};
  \addplot[only marks, mark=diamond*, mark size=2.30pt, mark options={{fill=inkDark, draw=white, line width=0.30pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x expr=\thisrow{{x}}+0.09, y=surr, y error=surr_s]{{data/fig6b.dat}};
  \addplot[only marks, mark=triangle*, mark size=2.35pt, mark options={{fill=inkBlue, draw=white, line width=0.40pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x expr=\thisrow{{x}}+0.27, y=icpe, y error=icpe_s]{{data/fig6b.dat}};
{lbl_b_block}
\end{{axis}}
\draw[black!55, line width=0.45pt] (98.64, 5.9) -- (98.64, 5.1) -- (124.90, 5.1) -- (124.90, 5.9);
\draw[black!55, line width=0.45pt] (132.31, 5.9) -- (132.31, 5.1) -- (158.56, 5.1) -- (158.56, 5.9);
\node[font=\fontsize{{6.2}}{{6.6}}\selectfont\bfseries, text=black] at (111.77, 2.7) {{1D Int}};
\node[font=\fontsize{{6.2}}{{6.6}}\selectfont\bfseries, text=black] at (145.43, 2.7) {{2D Int}};
""" + _FOOTER
    (OUT_DIR / "fig6_activity_gate_t2.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 7: Hybrid PGFPlots 2x4 physical fields (165.1 x 79.0 mm)
# ---------------------------------------------------------------------------
def _upsample_periodic_2d(arr: np.ndarray, n_out: int = 192, clip_bounds: bool = True) -> np.ndarray:
    """Exact 2D periodic Fourier zero-padding upsampler to eliminate 24x24 pixelation."""
    n_in_x, n_in_y = arr.shape
    spec = np.fft.fftshift(np.fft.fft2(arr))
    padded = np.zeros((n_out, n_out), dtype=np.complex128)
    sx = (n_out - n_in_x) // 2
    sy = (n_out - n_in_y) // 2
    padded[sx:sx + n_in_x, sy:sy + n_in_y] = spec
    out = np.fft.ifft2(np.fft.ifftshift(padded)).real * ((n_out * n_out) / (n_in_x * n_in_y))
    if clip_bounds:
        out = np.clip(out, float(arr.min()), float(arr.max()))
    return out


def _save_borderless_field(path: Path, arr: np.ndarray, cmap: str, vmin: float, vmax: float, contours: tuple | None = None, vcenter: float | None = None) -> None:
    from PIL import Image
    # 1.15 in @ 400 dpi = 460x460 px (>449 dpi on the 26.0 mm panel)
    fig = plt.figure(figsize=(1.15, 1.15), dpi=400)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    if vcenter is not None:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
        ax.imshow(arr.T, origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap=cmap, norm=norm, aspect="auto", interpolation="bilinear")
    else:
        ax.imshow(arr.T, origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="bilinear")
    if contours is not None:
        bxx, byy, comp_div, levels = contours
        ax.contour(bxx, byy, comp_div, levels=levels, colors="#141923", linewidths=1.35, alpha=0.45)
        ax.contour(bxx, byy, comp_div, levels=levels, colors="white", linewidths=0.72, alpha=0.96)
    ax.set_axis_off()
    fig.savefig(path, dpi=400, format="png", pad_inches=0.0)
    plt.close(fig)
    # Compact exact 256-level palette PNG (no dithering) to stay well under Kaggle's 1 MB script cap
    im = Image.open(path).convert("RGB").quantize(colors=256, dither=Image.Dither.NONE)
    im.save(path, format="PNG", optimize=True, compress_level=9)


def _save_borderless_cbar(path: Path, cmap: str, vmin: float, vmax: float, vcenter: float | None = None) -> None:
    from PIL import Image
    grad = np.linspace(vmin, vmax, 256).reshape(-1, 1)
    fig = plt.figure(figsize=(0.12, 1.15), dpi=400)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    if vcenter is not None:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
        ax.imshow(grad, origin="lower", cmap=cmap, norm=norm, aspect="auto")
    else:
        ax.imshow(grad, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_axis_off()
    fig.savefig(path, dpi=400, format="png", pad_inches=0.0)
    plt.close(fig)
    im = Image.open(path).convert("RGB").quantize(colors=256, dither=Image.Dither.NONE)
    im.save(path, format="PNG", optimize=True, compress_level=9)


def build_fig7() -> None:
    H = 74.5
    n_up = 192
    d = np.load(FROZEN / "fields_2d_fig7.npz")
    u_bar = d["b_u_mean_ref"]
    comp_div = d["b_comp_div"]
    v_ref = d["b_var_ref"]
    err_uni = d["b_var_uniform"] - v_ref
    err_icpe = d["b_var_ic_pe_eng"] - v_ref

    u0_ac = d["a_u0_ref"]
    d22_xy = d["a_d22_xy"]
    ac_s22 = d["a_var_c22"] - d["a_var_c24"]
    ac_s23 = d["a_var_c23"] - d["a_var_c24"]
    ac_e22 = np.abs(ac_s22)
    ac_e23 = np.abs(ac_s23)

    # Exact raw frozen metrics for corner badges
    rms_uni = float(np.sqrt(np.mean(err_uni ** 2)))
    rms_icpe = float(np.sqrt(np.mean(err_icpe ** 2)))
    max_e22 = float(ac_e22.max()) * 1e3
    max_e23 = float(ac_e23.max()) * 1e3

    vmax_b = float(max(np.abs(err_uni).max(), np.abs(err_icpe).max(), 1e-8))
    vmax_b_plot = max(vmax_b, 0.10)
    vmax_vref = max(float(v_ref.max()), 0.16)
    vmax_a = float(max(ac_e22.max(), ac_e23.max(), 1e-10))
    d22_max = float(d22_xy.max())

    # Periodic spectral upsampling (smooth fields & contours, zero blockiness)
    u_bar_up = _upsample_periodic_2d(u_bar, n_up, clip_bounds=True)
    comp_div_up = _upsample_periodic_2d(comp_div, n_up, clip_bounds=True)
    v_ref_up = _upsample_periodic_2d(v_ref, n_up, clip_bounds=True)
    err_uni_up = _upsample_periodic_2d(err_uni, n_up, clip_bounds=True)
    err_icpe_up = _upsample_periodic_2d(err_icpe, n_up, clip_bounds=True)
    u0_ac_up = _upsample_periodic_2d(u0_ac, n_up, clip_bounds=True)
    d22_xy_up = _upsample_periodic_2d(d22_xy, n_up, clip_bounds=True)
    ac_e22_up = np.clip(np.abs(_upsample_periodic_2d(ac_s22, n_up, clip_bounds=False)), 0.0, vmax_a)
    ac_e23_up = np.clip(np.abs(_upsample_periodic_2d(ac_s23, n_up, clip_bounds=False)), 0.0, vmax_a)

    contours = None
    if float(comp_div.max()) > 1e-6:
        lin = (np.arange(n_up) + 0.5) / n_up
        bxx, byy = np.meshgrid(lin, lin, indexing="ij")
        levels = np.linspace(float(comp_div.max()) * 0.35, float(comp_div.max()) * 0.85, 3)
        contours = (bxx, byy, comp_div_up, levels)

    panels = [
        ("a", u_bar_up,    "cividis", float(u_bar.min()),  float(u_bar.max()),  contours, None,
         r"\ntags{a}$\bar{u},\,(-\nabla\!\cdot\!\mathbf{F}')_+$", [0.90, 0.98, 1.06, 1.14], ["0.90","0.98","1.06","1.14"], "", ""),
        ("b", v_ref_up,    "cividis", float(v_ref.min()),  vmax_vref,           None,     None,
         r"\ntags{b}$\mathrm{Var}_{\mathrm{ref}}$", [0.04, 0.08, 0.12, 0.16], ["0.04","0.08","0.12","0.16"], "", ""),
        ("c", err_uni_up,  "RdBu_r",  -vmax_b_plot,        vmax_b_plot,         None,     None,
         r"\ntags{c}$\Delta\mathrm{Var}_{\mathrm{Unif}}$", [-0.10, -0.05, 0.0, 0.05, 0.10], ["$-0.10$","$-0.05$","0.00","0.05","0.10"], "",
         rf"$\mathrm{{RMS}}={rms_uni:.3f}$"),
        ("d", err_icpe_up, "RdBu_r",  -vmax_b_plot,        vmax_b_plot,         None,     None,
         r"\ntags{d}$\Delta\mathrm{Var}_{\mathrm{IC\text{-}Pe}}$", [-0.10, -0.05, 0.0, 0.05, 0.10], ["$-0.10$","$-0.05$","0.00","0.05","0.10"], "",
         rf"$\mathrm{{RMS}}={rms_icpe:.3f}$"),
        ("e", u0_ac_up,    "RdBu_r",  float(u0_ac.min()),  float(u0_ac.max()),  None,     0.0,
         r"\ntags{e}$u_{\mathbf{0}}$", [-0.6, -0.3, 0.0, 0.25], ["$-0.60$","$-0.30$","0.00","0.25"], "", ""),
        ("f", d22_xy_up,   "cividis", 0.0,                 d22_max,             None,     None,
         r"\ntags{f}$D_{2,2}$", [0.0, 2e-3, 4e-3, 6e-3], ["0","2","4","6"], r"$\times 10^{-3}$", ""),
        ("g", ac_e22_up,   "cividis", 0.0,                 vmax_a,              None,     None,
         r"\ntags{g}$|\Delta\mathrm{Var}_{2,2}|$", [0.0, 1e-3, 2e-3, 3e-3, 4e-3], ["0","1","2","3","4"], r"$\times 10^{-3}$",
         rf"$\max={max_e22:.2f}\!\times\!10^{{-3}}$"),
        ("h", ac_e23_up,   "cividis", 0.0,                 vmax_a,              None,     None,
         r"\ntags{h}$|\Delta\mathrm{Var}_{2,3}|$", [0.0, 1e-3, 2e-3, 3e-3, 4e-3], ["0","1","2","3","4"], r"$\times 10^{-3}$",
         rf"$\max={max_e23:.2f}\!\times\!10^{{-3}}$"),
    ]

    blocks = [
        # Rotated left row headers (clear of y-axis labels) + editorial row rule
        r"\node[font=\fontsize{6.8}{7.2}\selectfont\bfseries, text=black, rotate=90, anchor=center] at (2.2, 55.2) {2D Burgers};",
        r"\node[font=\fontsize{6.8}{7.2}\selectfont\bfseries, text=black, rotate=90, anchor=center] at (2.2, 20.6) {2D Allen--Cahn};",
        r"\draw[inkRule, line width=0.42pt] (5.5, 39.0) -- (162.5, 39.0);",
    ]
    pw = 26.0   # panel width & height (mm)
    cw = 2.0    # colorbar width (mm)
    x_cols = [12.8, 53.0, 92.2, 123.6]
    y_rows = [42.2, 7.6]

    for idx, (tag, arr, cmap, vmin, vmax, cont, vcenter, title, yticks, ytlabs, exp_lbl, badge_lbl) in enumerate(panels):
        r = idx // 4
        c = idx % 4
        px = x_cols[c]
        py = y_rows[r]

        _save_borderless_field(DATA_DIR / f"fig7_panel_{tag}.png", arr, cmap, vmin, vmax, cont, vcenter=vcenter)
        has_cb = c in (0, 1, 3)  # individual for (a,b,e,f); shared for (c,d) and (g,h)
        if has_cb:
            _save_borderless_cbar(DATA_DIR / f"fig7_cb_{tag}.png", cmap, vmin, vmax, vcenter=vcenter)

        ytl_opt = "yticklabels={0,0.5,1}" if c == 0 else "yticklabels=\\empty"
        ylabel_opt = "ylabel={$y$}," if c == 0 else ""
        xlabel_opt = "xlabel={$x$}," if r == 1 else ""
        xtl_opt = "xticklabels={0,0.5,1}" if r == 1 else "xticklabels=\\empty"
        tick_str = ",".join(f"{t:.6g}" for t in yticks)
        tlab_str = ",".join(ytlabs)
        exp_node = (
            rf"\node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south west, inner sep=0pt] at ({px+pw+0.3:.2f}, {py+pw+0.65:.2f}) {{{exp_lbl}}};"
            if (has_cb and exp_lbl) else ""
        )
        badge_node = (
            rf"  \node[font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, anchor=south east, fill=white, fill opacity=0.90, text opacity=1, draw=black!22, line width=0.25pt, inner sep=1.1pt] at (axis cs:0.96,0.04) {{{badge_lbl}}};"
            if badge_lbl else ""
        )
        t_x = px + 0.5 * pw

        xy_opts = ""
        if xlabel_opt and ylabel_opt:
            xy_opts = f"\n  {xlabel_opt} {ylabel_opt}"
        elif xlabel_opt:
            xy_opts = f"\n  {xlabel_opt}"
        elif ylabel_opt:
            xy_opts = f"\n  {ylabel_opt}"

        cb_block = ""
        if has_cb:
            cb_block = rf"""
\begin{{axis}}[
  scale only axis=true,
  at={{({px+pw+0.9:.2f}mm,{py:.2f}mm)}}, anchor=south west, width={cw:.2f}mm, height={pw:.2f}mm,
  xmin=0, xmax=1, ymin={vmin:.8g}, ymax={vmax:.8g},
  axis on top, axis lines=box,
  axis line style={{black!85, line width=0.40pt}},
  xtick=\empty,
  ytick pos=right,
  ytick={{{tick_str}}},
  yticklabels={{{tlab_str}}},
  scaled y ticks=false,
  tick align=outside, major tick length=1.2pt,
  tick style={{black!85, line width=0.35pt}},
  tick label style={{font=\fontsize{{6.1}}{{6.5}}\selectfont, text=black, xshift=-0.4pt}},
]
  \addplot graphics[xmin=0,xmax=1,ymin={vmin:.8g},ymax={vmax:.8g}] {{data/fig7_cb_{tag}.png}};
\end{{axis}}
{exp_node}"""

        blocks.append(rf"""
% Panel ({tag})
\node[font=\fontsize{{6.6}}{{7.0}}\selectfont, text=black, anchor=south]
  at ({t_x:.2f}, {py+pw+0.75:.2f}) {{{title}}};
\begin{{axis}}[
  scale only axis=true,
  at={{({px:.2f}mm,{py:.2f}mm)}}, anchor=south west, width={pw:.2f}mm, height={pw:.2f}mm,
  xmin=0, xmax=1, ymin=0, ymax=1,
  axis on top, axis lines=box,
  axis line style={{black!88, line width=0.45pt}},
  tick align=outside, major tick length=1.4pt,
  tick style={{black!88, line width=0.38pt}},
  tick label style={{font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black}},
  xtick={{0,0.5,1}}, ytick={{0,0.5,1}}, {xtl_opt}, {ytl_opt},{xy_opts}
  every axis x label/.style={{at={{(ticklabel cs:0.5)}}, anchor=north, yshift=-1.2pt, font=\fontsize{{6.8}}{{7.2}}\selectfont, text=black}},
  every axis y label/.style={{at={{(ticklabel cs:0.5)}}, rotate=90, anchor=south, yshift=1.4pt, font=\fontsize{{6.8}}{{7.2}}\selectfont, text=black}},
]
  \addplot graphics[xmin=0,xmax=1,ymin=0,ymax=1] {{data/fig7_panel_{tag}.png}};
{badge_node}
\end{{axis}}{cb_block}""")

    tex = _preamble(H) + "\n".join(blocks) + "\n" + _FOOTER
    (OUT_DIR / "fig7_physical_fields_2d.tex").write_text(tex, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    build_fig7()
    print(f"Generated 7 standalone JCP TikZ/PGFPlots .tex files in {OUT_DIR}")
    for p in sorted(OUT_DIR.glob("fig*.tex")):
        print(f"  {p.name}: {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
