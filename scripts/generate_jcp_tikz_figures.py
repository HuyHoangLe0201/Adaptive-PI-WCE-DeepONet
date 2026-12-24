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

% Pin math sizes so subscripts/superscripts stay >= 5.5 pt at 1:1 width (>= 5.0 pt at 0.92x)
\DeclareMathSizes{{8.5}}{{8.5}}{{6.2}}{{5.6}}
\DeclareMathSizes{{8.0}}{{8.0}}{{6.0}}{{5.6}}
\DeclareMathSizes{{7.6}}{{7.6}}{{5.8}}{{5.5}}
\DeclareMathSizes{{7.4}}{{7.4}}{{5.8}}{{5.5}}
\DeclareMathSizes{{7.2}}{{7.2}}{{5.7}}{{5.5}}
\DeclareMathSizes{{7.0}}{{7.0}}{{5.6}}{{5.5}}
\DeclareMathSizes{{6.8}}{{6.8}}{{5.6}}{{5.5}}
\DeclareMathSizes{{6.6}}{{6.6}}{{5.5}}{{5.5}}
\DeclareMathSizes{{6.4}}{{6.4}}{{5.5}}{{5.5}}
\DeclareMathSizes{{6.3}}{{6.3}}{{5.5}}{{5.5}}
\DeclareMathSizes{{6.2}}{{6.2}}{{5.5}}{{5.5}}
\DeclareMathSizes{{6.0}}{{6.0}}{{5.5}}{{5.5}}
\DeclareMathSizes{{5.9}}{{5.9}}{{5.5}}{{5.5}}
\DeclareMathSizes{{5.8}}{{5.8}}{{5.5}}{{5.5}}
\DeclareMathSizes{{5.6}}{{5.6}}{{5.5}}{{5.5}}
\DeclareMathSizes{{5.5}}{{5.5}}{{5.5}}{{5.5}}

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
    axis on top,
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
  keytxt/.style={{font=\fontsize{{6.0}}{{6.5}}\selectfont, text=black, anchor=center}},
  lbl/.style={{font=\fontsize{{6.2}}{{6.8}}\selectfont, text=black, align=center}},
  lbls/.style={{font=\fontsize{{6.0}}{{6.5}}\selectfont, text=black, align=center}},
  valtop/.style={{font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=west, rotate=90, inner sep=0.4pt}},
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
# Figure 1: Characteristics + weight contrast + causal DWR pipeline (165.1 x 66.0 mm)
# ---------------------------------------------------------------------------
def build_fig1() -> None:
    H = 66.0
    xs = np.linspace(0.0, 1.0, 240)
    amp = 0.22
    x_shift = 0.12
    t_end = 0.54  # < breaking time t_b = 1 / (2*pi*amp) ~ 0.723 (zero crossings; clean headroom above rays)

    # Exact Burgers characteristic velocity and divergence -d(u_0)/dx
    div_neg = -2.0 * np.pi * amp * np.cos(2.0 * np.pi * (xs - x_shift))
    psi_pos = np.maximum(div_neg, 0.0)
    # Unit-mean normalized quadratic compressive (signed) vs unsigned weighting (c = 2.0)
    c_focus = 2.0
    w_comp_raw = 1.0 + c_focus * (psi_pos ** 2) / (float(np.mean(psi_pos ** 2)) + 1e-8)
    w_comp_unit = w_comp_raw / (float(np.mean(w_comp_raw)) + 1e-8)
    w_unsig_raw = 1.0 + c_focus * (div_neg ** 2) / (float(np.mean(div_neg ** 2)) + 1e-8)
    w_unsig_unit = w_unsig_raw / (float(np.mean(w_unsig_raw)) + 1e-8)

    # Common affine display map so baseline w=1/(1+c) -> 0.32 (clears x-axis label below) and signed peak 3.0 -> 1.04
    w_base = float(w_comp_unit.min())
    w_top = float(w_comp_unit.max())
    y_base = 0.32
    y_top = 1.04
    w_comp_plot = y_base + (y_top - y_base) * (w_comp_unit - w_base) / max(w_top - w_base, 1e-12)
    w_unsig_plot = y_base + (y_top - y_base) * (w_unsig_unit - w_base) / max(w_top - w_base, 1e-12)

    write_pgfplots_dat(DATA_DIR / "fig1_weight_comp.dat", {"x": xs, "w": w_comp_plot})
    write_pgfplots_dat(DATA_DIR / "fig1_weight_unsig.dat", {"x": xs, "w": w_unsig_plot})
    write_closed_band_dat(DATA_DIR / "fig1_weight_fill.dat", xs, np.full_like(xs, y_base), w_comp_plot)

    # Exact compressive interval where -du_0/dx > 0
    x_l = x_shift + 0.25   # 0.37
    x_r = x_shift + 0.75   # 0.87
    x_shock = 0.5 * (x_l + x_r)  # 0.62
    x_l_top = x_l + t_end * amp * np.sin(2.0 * np.pi * (x_l - x_shift))
    x_r_top = x_r + t_end * amp * np.sin(2.0 * np.pi * (x_r - x_shift))

    # Build straight characteristic ray draw commands (23 rays across [0, 1])
    ray_lines = []
    for x0 in np.linspace(0.0, 1.0, 23):
        u0 = amp * np.sin(2.0 * np.pi * (x0 - x_shift))
        x1 = x0 + t_end * u0
        if x_l - 1e-9 <= x0 <= x_r + 1e-9:
            style = "inkDark, line width=0.52pt"
        else:
            style = "inkLight, line width=0.44pt"
        ray_lines.append(f"  \\draw[{style}] (axis cs:{x0:.4f},0) -- (axis cs:{x1:.4f},{t_end:.4f});")
    rays_tikz = "\n".join(ray_lines)

    # Exact mm positions of compressive support boundaries (Tier 1 & Tier 2 share at.x=8.5, width=65.0)
    ax_x0 = 8.5
    ax_w = 65.0
    x_l_mm = ax_x0 + x_l * ax_w
    x_r_mm = ax_x0 + x_r * ax_w

    tex = _preamble(H) + rf"""
% Subtle center hairline divider
\draw[inkRule, line width=0.50pt] (76.5, 2.5) -- (76.5, 63.5);

% ==================== PANEL a ====================
\node[paneltitle] at (2.0, 63.2) {{\ntag{{a}}Decoupled compressive calibration}};

% Tier 1: Space-time Burgers characteristic convergence (x, t)
\begin{{axis}}[
  at={{(8.5mm,38.4mm)}}, anchor=south west, width=65.0mm, height=20.8mm,
  scale only axis=true,
  xmin=0, xmax=1, ymin=0, ymax=0.84,
  ticks=none,
  axis lines=left,
  axis line style={{inkRule, line width=0.50pt, -}},
  axis background/.style={{fill=white}},
  clip=true,
]
  % Shaded converging shock corridor polygon
  \fill[inkBlue, fill opacity=0.12]
    (axis cs:{x_l:.4f},0) -- (axis cs:{x_r:.4f},0)
    -- (axis cs:{x_r_top:.4f},{t_end:.4f}) -- (axis cs:{x_l_top:.4f},{t_end:.4f}) -- cycle;
{rays_tikz}
  % Shock corridor boundary rays and central focus line
  \draw[inkBlue, line width=0.72pt] (axis cs:{x_l:.4f},0) -- (axis cs:{x_l_top:.4f},{t_end:.4f});
  \draw[inkBlue, line width=0.72pt] (axis cs:{x_r:.4f},0) -- (axis cs:{x_r_top:.4f},{t_end:.4f});
  \draw[inkBlue, densely dashed, line width=0.95pt] (axis cs:{x_shock:.4f},0) -- (axis cs:{x_shock:.4f},{t_end:.4f});

  % Direct labels in clean headroom band above rays (t in [0.54, 0.84])
  \node[font=\fontsize{{5.6}}{{6.1}}\selectfont, text=black, anchor=north, align=center]
    at (axis cs:0.15,0.83) {{Rarefaction\\$\nabla\!\cdot\!\mathbf{{F}}'>0$}};
  \node[font=\fontsize{{5.6}}{{6.1}}\selectfont, text=black, anchor=north, align=center]
    at (axis cs:{x_shock:.4f},0.83) {{Shock convergence\\$(-\nabla\!\cdot\!\mathbf{{F}}')_+>0$}};
\end{{axis}}
\node[font=\fontsize{{6.0}}{{6.4}}\selectfont, text=black, anchor=east] at (7.4, 48.8) {{$t$}};

% Vertical alignment guide lines bridging Tier 1 compressive base -> Tier 2 weight support
\draw[inkBlue!45, densely dotted, line width=0.52pt] ({x_l_mm:.2f}, 38.4) -- ({x_l_mm:.2f}, 34.8);
\draw[inkBlue!45, densely dotted, line width=0.52pt] ({x_r_mm:.2f}, 38.4) -- ({x_r_mm:.2f}, 34.8);

% Tier 2: Vertically aligned signed vs unsigned weight contrast
\begin{{axis}}[
  at={{(8.5mm,21.6mm)}}, anchor=south west, width=65.0mm, height=13.2mm,
  scale only axis=true,
  xmin=0, xmax=1, ymin=0, ymax=1.24,
  ticks=none,
  axis lines=left,
  axis line style={{inkRule, line width=0.50pt, -}},
  axis background/.style={{fill=white}},
  clip=true,
]
  \draw[inkBlue!30, densely dotted, line width=0.45pt] (axis cs:{x_l:.4f},{y_base:.2f}) -- (axis cs:{x_l:.4f},1.22);
  \draw[inkBlue!30, densely dotted, line width=0.45pt] (axis cs:{x_r:.4f},{y_base:.2f}) -- (axis cs:{x_r:.4f},1.22);
  \addplot[fill=inkBlue, fill opacity=0.13, draw=none] table[x=x, y=y]{{data/fig1_weight_fill.dat}} -- cycle;
  \draw[inkMid, dashed, line width=0.70pt] (axis cs:0,{y_base:.2f}) -- (axis cs:1,{y_base:.2f});
  \addplot[inkRust, dashed, line width=0.85pt] table[x=x, y=w]{{data/fig1_weight_unsig.dat}};
  \addplot[inkBlue, line width=1.15pt] table[x=x, y=w]{{data/fig1_weight_comp.dat}};

  % Direct labels in open whitespace (baseline label clears ymin=0 cleanly)
  \node[font=\fontsize{{5.5}}{{5.9}}\selectfont, text=black, anchor=south]
    at (axis cs:0.17,0.72) {{Unsigned $|\nabla\!\cdot\!\mathbf{{F}}'|$}};
  \node[font=\fontsize{{5.8}}{{6.2}}\selectfont, text=black, anchor=west]
    at (axis cs:0.74,0.92) {{$w_{{\mathrm{{comp}}}}(x)$}};
  \node[font=\fontsize{{5.5}}{{5.9}}\selectfont, text=black, anchor=north, inner sep=0.6pt]
    at (axis cs:0.25,0.28) {{$w_{{\mathbf{{0}}}}\!\equiv\!1$}};
\end{{axis}}
\node[font=\fontsize{{5.8}}{{6.2}}\selectfont, text=black, anchor=east] at (7.4, 28.2) {{$w(x)$}};
\node[font=\fontsize{{5.8}}{{6.2}}\selectfont, text=black, anchor=north east] at (73.5, 21.0) {{$x\in\mathbb{{T}}_L^d$}};

% Tier 3: Open-canvas curly-brace algebraic loss split (zero boxes)
\draw[inkRule, line width=0.45pt] (5.0, 16.8) -- (73.5, 16.8);
\node[font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black, anchor=east] at (10.3, 9.6) {{$\mathcal{{L}}_{{\mathrm{{PDE}}}}$}};
\draw[inkDark, line width=0.65pt, decorate, decoration={{brace, amplitude=3.0pt}}] (12.0, 4.4) -- (12.0, 14.8);

% Upper lane: Mean |alpha| = 0
\draw[inkMid, line width=1.20pt] (13.6, 10.9) -- (13.6, 14.3);
\node[font=\fontsize{{5.8}}{{6.2}}\selectfont, text=black, anchor=west] at (14.8, 12.6)
  {{$|\alpha|=0\colon\;\; w_{{\mathbf{{0}}}}\!\equiv\!1$}};
\draw[-{{Stealth[length=1.7mm,width=1.1mm]}}, inkMid, line width=0.75pt] (45.2, 12.6) -- (52.4, 12.6);
\node[font=\fontsize{{5.8}}{{6.2}}\selectfont, text=black, anchor=west] at (53.6, 12.6)
  {{Unbiased $\hat{{u}}_{{\mathbf{{0}}}}$}};

% Lower lane: Stochastic modes |alpha| >= 1
\draw[inkBlue, line width=1.20pt] (13.6, 4.9) -- (13.6, 8.3);
\node[font=\fontsize{{5.8}}{{6.2}}\selectfont, text=black, anchor=west] at (14.8, 6.6)
  {{$|\alpha|\!\ge\!1\colon\;\; \mathrm{{sg}}(w_{{\mathrm{{comp}}}})+\mathcal{{L}}_{{\mathrm{{eng}}}}$}};
\draw[-{{Stealth[length=1.7mm,width=1.1mm]}}, inkBlue, line width=0.88pt] (45.2, 6.6) -- (52.4, 6.6);
\node[font=\fontsize{{5.8}}{{6.2}}\selectfont, text=black, anchor=west] at (53.6, 6.6)
  {{$B_{{\mathrm{{norm}}}}\!\to\!0,\; e_{{\mathrm{{var}}}}\!\downarrow$}};

% ==================== PANEL b ====================
\node[paneltitle] at (78.5, 63.2) {{\ntag{{b}}Three-way hybrid DWR \& adaptive selection}};

% 3-column headers + hairline rules
\node[font=\fontsize{{5.5}}{{5.9}}\selectfont\bfseries, text=black, anchor=base west] at (78.8, 59.1) {{1. Partition \& blindness}};
\draw[inkRule, line width=0.45pt] (78.8, 58.0) -- (99.4, 58.0);
\node[font=\fontsize{{5.5}}{{5.9}}\selectfont\bfseries, text=black, anchor=base west] at (101.6, 59.1) {{2. Tangents \& back-reaction}};
\draw[inkRule, line width=0.45pt] (101.6, 58.0) -- (142.2, 58.0);
\node[font=\fontsize{{5.5}}{{5.9}}\selectfont\bfseries, text=black, anchor=base west] at (144.2, 59.1) {{3. Alg.\,1}};
\draw[inkRule, line width=0.45pt] (144.2, 58.0) -- (163.2, 58.0);

% ---- Column 1: Compact index-lattice icon + left-bar status callouts ----
\def\gx{{81.6}}
\def\gy{{42.6}}
\def\wone{{9.2}}
\def\wtwo{{6.8}}
\def\hone{{6.8}}
\def\htwo{{5.8}}

\fill[inkBlue!85] (\gx, \gy) rectangle ({{\gx+\wone}}, {{\gy+\hone}});
\fill[black!10] ({{\gx+\wone}}, \gy) rectangle ({{\gx+\wone+\wtwo}}, {{\gy+\hone}});
\fill[black!5] (\gx, {{\gy+\hone}}) rectangle ({{\gx+\wone}}, {{\gy+\hone+\htwo}});
\fill[white] ({{\gx+\wone}}, {{\gy+\hone}}) rectangle ({{\gx+\wone+\wtwo}}, {{\gy+\hone+\htwo}});

\draw[inkMid, line width=0.42pt] (\gx, \gy) rectangle ({{\gx+\wone+\wtwo}}, {{\gy+\hone+\htwo}});
\draw[inkMid, line width=0.42pt] ({{\gx+\wone}}, \gy) -- ({{\gx+\wone}}, {{\gy+\hone+\htwo}});
\draw[inkMid, line width=0.42pt] (\gx, {{\gy+\hone}}) -- ({{\gx+\wone+\wtwo}}, {{\gy+\hone}});

\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, black!85, line width=0.55pt]
  ({{\gx-0.15}}, {{\gy-0.15}}) -- ({{\gx+\wone+\wtwo+1.6}}, {{\gy-0.15}});
\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, black!85, line width=0.55pt]
  ({{\gx-0.15}}, {{\gy-0.15}}) -- ({{\gx-0.15}}, {{\gy+\hone+\htwo+1.4}});

\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=white] at ({{\gx+0.5*\wone}}, {{\gy+0.5*\hone}}) {{$\mathcal{{J}}_{{\mathrm{{act}}}}$}};
\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black] at ({{\gx+\wone+0.5*\wtwo}}, {{\gy+0.5*\hone}}) {{$\mathcal{{J}}_{{\Delta K_t}}$}};
\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black] at ({{\gx+0.5*\wone}}, {{\gy+\hone+0.5*\htwo}}) {{$\mathcal{{J}}_{{\Delta P}}$}};
\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black] at ({{\gx+\wone+0.5*\wtwo}}, {{\gy+\hone+0.5*\htwo}}) {{$\mathcal{{J}}_{{\mathrm{{c}}}}$}};

\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black, anchor=north] at ({{\gx+\wone}}, {{\gy-0.5}}) {{$K_t$}};
\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black, anchor=east]  at ({{\gx-0.5}}, {{\gy+\hone}}) {{$P$}};

% Status callout (TOP): Omitted blind modes
\draw[inkRust, line width=1.25pt] (79.4, 30.2) -- (79.4, 36.6);
\node[font=\fontsize{{5.5}}{{6.3}}\selectfont, text=black, anchor=west, align=left] at (80.8, 33.4)
  {{Omitted $\hat{{u}}_\alpha\!\equiv\!0$\\$\nabla_{{u_\alpha}}Q\!=\!0$ (blind)}};

% Status callout (BOTTOM): Active adjoint target for zero-crossing feedback loop
\draw[inkBlue, line width=1.25pt] (79.4, 20.6) -- (79.4, 27.0);
\node[font=\fontsize{{5.5}}{{6.3}}\selectfont, text=black, anchor=west, align=left] at (80.8, 23.8)
  {{Active $\hat{{u}}_\alpha\!\neq\!0$\\Adjoint $z_{{\mathrm{{act}}}}$}};

% ---- Column 2: 4 aligned residual -> tangent -> indicator channels ----
% Row 1: Active NN (y = 51.5)
\node[font=\fontsize{{5.6}}{{6.0}}\selectfont, text=black, anchor=center] at (104.8, 51.5) {{$R_{{\mathrm{{act}}}}$}};
\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, inkBlue, line width=0.72pt] (108.0, 51.5) -- (111.8, 51.5);
\node[font=\fontsize{{5.6}}{{6.0}}\selectfont, text=black, anchor=center] at (115.2, 51.5) {{$\tilde{{e}}_{{\mathrm{{NN}}}}$}};
\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, inkBlue, line width=0.72pt] (118.6, 51.5) -- (124.2, 51.5);
\node[font=\fontsize{{5.6}}{{6.0}}\selectfont, text=black, anchor=west] at (125.0, 51.5) {{$\eta_{{\mathrm{{NN}}}}^{{(2)}}$}};
\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black, anchor=west] at (103.0, 47.0)
  {{$\eta_{{\mathrm{{NN}}}}^{{(1)}}\!+\!Q(\tilde{{e}}_{{\mathrm{{NN}}}})\!+\!\eta_{{\mathrm{{NN}}}}^{{\mathrm{{hess}}}}$}};

% Row 2: Temporal shell (y = 41.5)
\node[font=\fontsize{{5.6}}{{6.0}}\selectfont, text=black, anchor=center] at (104.8, 41.5) {{$R_{{\Delta K_t}}$}};
\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, inkDark, line width=0.65pt] (108.2, 41.5) -- (111.8, 41.5);
\node[font=\fontsize{{5.6}}{{6.0}}\selectfont, text=black, anchor=center] at (115.2, 41.5) {{$\tilde{{e}}_{{\Delta K_t}}$}};
\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, inkDark, line width=0.65pt] (118.8, 41.5) -- (124.2, 41.5);
\node[font=\fontsize{{5.5}}{{5.9}}\selectfont, text=black, anchor=west] at (125.0, 41.5) {{$Q(\tilde{{e}}_{{K_t}})\!+\!\eta_{{K_t}}^{{\mathrm{{fb}}}}$}};

% Row 3: Chaos order shell (y = 32.5)
\node[font=\fontsize{{5.6}}{{6.0}}\selectfont, text=black, anchor=center] at (104.8, 32.5) {{$R_{{\Delta P}}$}};
\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, inkDark, line width=0.65pt] (108.2, 32.5) -- (111.8, 32.5);
\node[font=\fontsize{{5.6}}{{6.0}}\selectfont, text=black, anchor=center] at (115.2, 32.5) {{$\tilde{{e}}_{{\Delta P}}$}};
\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, inkDark, line width=0.65pt] (118.8, 32.5) -- (124.2, 32.5);
\node[font=\fontsize{{5.5}}{{5.9}}\selectfont, text=black, anchor=west] at (125.0, 32.5) {{$Q(\tilde{{e}}_P)\!+\!\eta_P^{{\mathrm{{fb}}}}$}};

% Row 4: Corner shell (y = 23.5)
\node[font=\fontsize{{5.6}}{{6.0}}\selectfont, text=black, anchor=center] at (104.8, 23.5) {{$R_{{\mathrm{{c}}}}$}};
\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, inkMid, line width=0.60pt] (108.2, 23.5) -- (111.8, 23.5);
\node[font=\fontsize{{5.6}}{{6.0}}\selectfont, text=black, anchor=center] at (115.2, 23.5) {{$\tilde{{e}}_{{\mathrm{{c}}}}$}};
\draw[-{{Stealth[length=1.4mm,width=0.95mm]}}, inkMid, line width=0.60pt] (118.8, 23.5) -- (124.2, 23.5);
\node[font=\fontsize{{5.5}}{{5.9}}\selectfont, text=black, anchor=west] at (125.0, 23.5) {{$Q(\tilde{{e}}_{{\mathrm{{c}}}})\!+\!\eta_{{\mathrm{{c}}}}^{{\mathrm{{fb}}}}$}};

% Zero-crossing nonlinear back-reaction feedback bus (inkRust) into Adjoint z_act
\fill[inkRust] (121.2, 41.5) circle (0.52);
\fill[inkRust] (121.2, 32.5) circle (0.52);
\fill[inkRust] (121.2, 23.5) circle (0.52);
\draw[-{{Stealth[length=1.6mm,width=1.1mm]}}, inkRust, line width=0.80pt]
  (121.2, 41.5) -- (121.2, 17.4) -- (86.0, 17.4) -- (86.0, 20.4);
\node[fill=white, fill opacity=0.96, text opacity=1, inner sep=0.9pt,
      font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black, anchor=center]
  at (103.8, 17.4) {{back-reaction $\eta_S^{{\mathrm{{fb}}}}$ via $\Pi_{{\mathrm{{act}}}}\mathcal{{N}}_{{\mathrm{{ref}}}}(\hat{{u}}\!+\!\tilde{{e}}_S)$}};

% ---- Column 3: Aligned magnitude bars (Alg. 1 selector) ----
\draw[inkMid, line width=0.52pt] (144.6, 20.8) -- (144.6, 55.2);

% Bar 1: NN
\fill[inkMid!55] (144.6, 50.0) rectangle (151.4, 52.6);
\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black, anchor=south west, inner sep=0.2pt]
  at (145.0, 53.0) {{$|\eta_{{\mathrm{{NN}}}}^{{(2)}}|$}};

% Bar 2: K_t (dominant winning action a*)
\fill[inkBlue] (144.6, 40.2) rectangle (156.2, 42.8);
\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black, anchor=south west, inner sep=0.2pt]
  at (145.0, 43.3) {{$|\eta_{{K_t}}^{{\mathrm{{net}}}}|$}};
\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black, anchor=west]
  at (156.7, 41.5) {{$\leftarrow a^*$}};

% Bar 3: P
\fill[inkMid!55] (144.6, 31.2) rectangle (149.8, 33.8);
\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black, anchor=south west, inner sep=0.2pt]
  at (145.0, 34.3) {{$|\eta_P^{{\mathrm{{net}}}}|$}};

% Bar 4: Corner
\fill[inkLight!75] (144.6, 22.2) rectangle (147.2, 24.8);
\node[font=\fontsize{{5.5}}{{5.8}}\selectfont, text=black, anchor=south west, inner sep=0.2pt]
  at (145.0, 25.3) {{$|\eta_{{\mathrm{{c}}}}^{{\mathrm{{net}}}}|$}};

% ---- Bottom summary strip (Panel b) ----
\draw[inkRule, line width=0.45pt] (78.8, 13.8) -- (163.2, 13.8);
\node[font=\fontsize{{6.0}}{{6.5}}\selectfont, text=black, anchor=center]
  at (121.0, 9.8) {{$\displaystyle \Delta Q \approx \eta_{{\mathrm{{NN}}}}^{{(2)}} + \sum_{{S\in\{{K_t,P,\mathrm{{c}}\}}}} \eta_S^{{\mathrm{{net}}}}$}};
\node[font=\fontsize{{5.8}}{{6.2}}\selectfont, text=black, anchor=center]
  at (121.0, 4.3) {{\textbf{{Alg.\,1:}}\; $a^*=\arg\max_S|\eta_S|$ \;\;$\vert$\;\; Gates: $\rho_{{\mathrm{{lin}}}},\;\kappa_S,\;\langle D_{{2,2}}\rangle>\tau_{{\mathrm{{cl}}}}$}};
""" + _FOOTER
    (OUT_DIR / "fig1_method_schematic.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 2: Burgers synced dual-track ablation + Panel B dumbbell (165.1 x 64.0 mm)
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    H = 64.0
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
    bn_od = [m2["schemes"][s]["regimes"]["OOD_nu0.02_sig0.20"]["summary"]["B_norm"]["mean"] for s in schemes_a]

    write_pgfplots_dat(DATA_DIR / "fig2a.dat", {
        "x": xa, "ev_id": ev_id, "ev_id_s": ev_id_s,
        "ev_od": ev_od, "ev_od_s": ev_od_s,
        "bn_id": bn_id, "bn_od": bn_od,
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
        rf"  \draw[black!28, line width=0.75pt] (axis cs:{i},{vi:.6f}) -- (axis cs:{i},{vo:.6f});"
        for i, (vi, vo) in enumerate(zip(ev_id, ev_od))
    )
    stems_a_bot = "\n".join(
        rf"  \draw[black!24, line width=0.70pt] (axis cs:{i},{bi:.6f}) -- (axis cs:{i},{bo:.6f});"
        for i, (bi, bo) in enumerate(zip(bn_id, bn_od))
    )

    stems_b = "\n".join(
        rf"  \draw[black!30, line width=0.85pt] (axis cs:{i},{vi:.6f}) -- (axis cs:{i},{vo:.6f});"
        for i, (vi, vo) in enumerate(zip(evb_id, evb_od))
    )
    lbl_b_lines = []
    for i, (vi, ei, vo, eo) in enumerate(zip(evb_id, evb_id_s, evb_od, evb_od_s)):
        if vo >= vi:
            lbl_b_lines.append(
                rf"  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:{i},{vo+eo+0.020:.4f}) {{{vo:.3f}}};"
            )
            lbl_b_lines.append(
                rf"  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=north, inner sep=0.6pt] at (axis cs:{i},{max(vi-ei-0.020,0.06):.4f}) {{{vi:.3f}}};"
            )
        else:
            lbl_b_lines.append(
                rf"  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:{i},{vi+ei+0.020:.4f}) {{{vi:.3f}}};"
            )
            lbl_b_lines.append(
                rf"  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=north, inner sep=0.6pt] at (axis cs:{i},{max(vo-eo-0.020,0.06):.4f}) {{{vo:.3f}}};"
            )
    lbl_block = "\n".join(lbl_b_lines)

    tex = _preamble(H) + rf"""
% ==================== PANEL a (synced dual-track, zero dual-y-axis collision) ====================
\node[paneltitle] at (2.0, 61.2) {{\ntag{{a}}$w_{{\mathbf{{0}}}}\neq 1$ ($e_{{\mathrm{{var}}}},\,B_{{\mathrm{{norm}}}}$)}};
\node[keytxt] at (43.5, 56.8) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkBlue,line width=0.85pt] (0,0)--(3.2mm,0);\fill[inkBlue,draw=white,line width=0.25pt] (1.6mm,0) circle[radius=0.72mm];}} Int ($\nu=0.04,\sigma=0.15$)\hspace{{3.4mm}}%
  \tikz[baseline=-0.35ex]{{\draw[inkRust,dashed,line width=0.85pt] (0,0)--(3.2mm,0);\draw[inkRust,fill=white,line width=0.85pt] (1.6mm,0) ++(-0.62mm,-0.62mm) rectangle +(1.24mm,1.24mm);}} Bnd ($\nu=0.02,\sigma=0.20$)%
}};

% Upper synced track: variance error e_var
\begin{{axis}}[
  jcpopen,
  at={{(14.0mm,28.8mm)}}, anchor=south west, width=61.6mm, height=24.0mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=4.55,
  ymin=0.18, ymax=0.64,
  ytick={{0.2,0.4,0.6}},
  xtick={{0,1,2,3,4}},
  xticklabels=\empty,
  x tick style={{draw=none}},
  ylabel={{$e_{{\mathrm{{var}}}}$}},
  error bars/error bar style={{black!78, line width=0.45pt}},
  error bars/error mark options={{rotate=90, mark size=1.2pt, line width=0.45pt}},
]
  \fill[black!5] (axis cs:3.55,0.18) rectangle (axis cs:4.45,0.64);
{stems_a_top}
  \addplot[inkBlue, draw opacity=0.45, line width=0.75pt, forget plot] table[x=x, y=ev_id]{{data/fig2a.dat}};
  \addplot[inkRust, dashed, draw opacity=0.55, line width=0.75pt, forget plot] table[x=x, y=ev_od]{{data/fig2a.dat}};
  \addplot[only marks, mark=*, mark size=1.95pt,
           mark options={{fill=inkBlue, draw=white, line width=0.35pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=ev_id, y error=ev_id_s]{{data/fig2a.dat}};
  \addplot[only marks, mark=square*, mark size=1.80pt,
           mark options={{fill=white, draw=inkRust, line width=0.90pt}},
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=ev_od, y error=ev_od_s]{{data/fig2a.dat}};
  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=south] at (axis cs:4,{ev_od[4]+ev_od_s[4]+0.020:.4f}) {{{ev_od[4]:.3f}}};
  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=north] at (axis cs:4,{ev_id[4]-ev_id_s[4]-0.018:.4f}) {{{ev_id[4]:.3f}}};
\end{{axis}}

% Lower synced track: radial bias B_norm
\begin{{axis}}[
  jcpopen,
  at={{(14.0mm,9.8mm)}}, anchor=south west, width=61.6mm, height=16.6mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=4.55,
  ymin=-0.26, ymax=0.055,
  ytick={{-0.24,-0.12,0.00}},
  yticklabels={{$-0.24$,$-0.12$,$0.00$}},
  xtick={{0,1,2,3,4}},
  xticklabels={{Unif,RAD,Uns.\\$\nabla$,Signed,S+Eng}},
  xticklabel style={{font=\fontsize{{6.0}}{{6.8}}\selectfont, text=black, align=center}},
  ylabel={{$B_{{\mathrm{{norm}}}}$}},
]
  \fill[black!5] (axis cs:3.55,-0.26) rectangle (axis cs:4.45,0.055);
  \draw[inkMid, densely dotted, line width=0.55pt] (axis cs:-0.55,0) -- (axis cs:4.55,0);
  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=south west, inner sep=0.4pt]
    at (axis cs:-0.48,0.009) {{$B_{{\mathrm{{norm}}}}=0$}};
{stems_a_bot}
  \addplot[inkBlue, line width=0.95pt, mark=*, mark size=1.75pt,
           mark options={{fill=inkBlue, draw=white, line width=0.32pt}}]
    table[x=x, y=bn_id]{{data/fig2a.dat}};
  \addplot[inkRust, dashed, line width=0.95pt, mark=square*, mark size=1.60pt,
           mark options={{fill=white, draw=inkRust, line width=0.90pt}}]
    table[x=x, y=bn_od]{{data/fig2a.dat}};
\end{{axis}}

% ==================== PANEL b (paired vertical dumbbell chart) ====================
\node[paneltitle] at (85.0, 61.2) {{\ntag{{b}}$w_{{\mathbf{{0}}}}\equiv 1$ (Panel B, $e_{{\mathrm{{var}}}}$)}};
\node[keytxt] at (127.0, 56.8) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkBlue,line width=0.85pt] (0,0)--(3.2mm,0);\fill[inkBlue,draw=white,line width=0.25pt] (1.6mm,0) circle[radius=0.72mm];}} Int ($\nu=0.04,\sigma=0.15$)\hspace{{3.4mm}}%
  \tikz[baseline=-0.35ex]{{\draw[inkRust,dashed,line width=0.85pt] (0,0)--(3.2mm,0);\draw[inkRust,fill=white,line width=0.85pt] (1.6mm,0) ++(-0.62mm,-0.62mm) rectangle +(1.24mm,1.24mm);}} Bnd ($\nu=0.02,\sigma=0.20$)%
}};

\begin{{axis}}[
  jcpbar,
  at={{(95.2mm,9.8mm)}}, anchor=south west, width=67.4mm, height=43.0mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=6.55,
  ymin=0.18, ymax=0.65,
  ytick={{0.2,0.3,0.4,0.5,0.6}},
  xtick={{0,1,2,3,4,5,6}},
  xticklabels={{Unif,RBA,RAD,SA-P,Uns.\\$\nabla$,Signed,S+Eng}},
  xticklabel style={{font=\fontsize{{5.9}}{{6.7}}\selectfont, text=black, align=center}},
  ylabel={{$e_{{\mathrm{{var}}}}$}},
  error bars/error bar style={{black!78, line width=0.45pt}},
  error bars/error mark options={{rotate=90, mark size=1.2pt, line width=0.45pt}},
]
  \fill[black!5] (axis cs:5.55,0.18) rectangle (axis cs:6.45,0.65);
{stems_b}
  \addplot[inkBlue, draw opacity=0.42, line width=0.70pt, forget plot] table[x=x, y=ev_id]{{data/fig2b.dat}};
  \addplot[inkRust, dashed, draw opacity=0.50, line width=0.70pt, forget plot] table[x=x, y=ev_od]{{data/fig2b.dat}};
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
    H = 64.0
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
    ikt = [dwr[r][s][q]["summary"]["I_Kt"]["mean"] for r, s, q in entries]
    write_pgfplots_dat(DATA_DIR / "fig3b.dat", {
        "x": list(range(len(entries))), "i1": i1, "i2": i2, "ikt": ikt,
    })

    # Panel (a) vertical dumbbell contraction arrows (drawn behind markers)
    arrows_a = []
    for idx, (vd, vf) in enumerate(zip(i_dir, i_fb)):
        diff = vf - vd
        if abs(diff) > 0.18:
            tip = vf - 0.14 if diff > 0 else vf + 0.14
            arrows_a.append(
                rf"  \draw[-{{Stealth[length=1.5mm,width=1.0mm]}}, black!55, line width=0.75pt] (axis cs:{idx},{vd:.5f}) -- (axis cs:{idx},{tip:.5f});"
            )
    arrows_a_block = "\n".join(arrows_a)

    # Panel (b) minimalist monochrome + focal stem-and-dot stems drawn from y=0 to each value
    stems_b = []
    for idx, (v1, v2, vk) in enumerate(zip(i1, i2, ikt)):
        stems_b.append(rf"  \draw[inkMid!75, line width=0.95pt] (axis cs:{idx-0.22:.2f},0) -- (axis cs:{idx-0.22:.2f},{v1:.5f});")
        stems_b.append(rf"  \draw[inkBlue, line width=1.05pt] (axis cs:{idx:.2f},0) -- (axis cs:{idx:.2f},{v2:.5f});")
        stems_b.append(rf"  \draw[inkDark!80, line width=0.95pt] (axis cs:{idx+0.22:.2f},0) -- (axis cs:{idx+0.22:.2f},{vk:.5f});")
    stems_b_block = "\n".join(stems_b)

    ann_b = []
    for idx, v in enumerate(i1):
        if v < -0.3:
            vy = -5.08 if v < -4.0 else v - 0.16
            ann_b.append(
                rf"  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=north, fill=white, fill opacity=0.90, text opacity=1, inner sep=0.4pt] at (axis cs:{idx-0.22:.2f},{vy:.3f}) {{$-{abs(v):.2f}$}};"
            )
    for idx, v in enumerate(i2):
        halo = ", fill=white, fill opacity=0.82, text opacity=1" if abs(v - 1.0) < 0.2 else ""
        ann_b.append(
            rf"  \node[valtop{halo}] at (axis cs:{idx:.2f},{v+0.18:.3f}) {{{v:.2f}}};"
        )
    ann_b_block = "\n".join(ann_b)

    tex = _preamble(H) + rf"""
% ==================== PANEL a ====================
\node[paneltitle] at (2.0, 61.2) {{\ntag{{a}}$I_{{\mathrm{{dir}}}}\!\mapsto\!I_{{\mathrm{{fb}}}}$}};
\node[keytxt] at (41.0, 56.6) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkMid,fill=white,line width=0.95pt] (0,0) circle[radius=0.80mm];}} $I_{{\mathrm{{dir}}}}$\hspace{{1.6mm}}%
  \tikz[baseline=-0.35ex]{{\draw[-{{Stealth[length=1.4mm,width=0.95mm]}},black!55,line width=0.75pt] (0,0)--(3.2mm,0);}}\hspace{{1.6mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkBlue,draw=white,line width=0.35pt] (0,0) circle[radius=0.85mm];}} $I_{{\mathrm{{fb}}}}$\hspace{{3.0mm}}%
  \tikz[baseline=-0.4ex]{{\fill[black!12,draw=inkMid,line width=0.25pt] (0,0) rectangle (2.8mm,1.8mm);\draw[inkMid,dashed,line width=0.6pt] (0,0.9mm)--(2.8mm,0.9mm);}} $I=1\pm 0.1$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(10.5mm,13.5mm)}}, anchor=south west, width=67.5mm, height=39.5mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=7.55,
  ymin=-2.00, ymax=3.30,
  ytick={{-2,-1,0,1,2,3}},
  xtick={{0,1,2,3,4,5,6,7}},
  xticklabels={{{{(3,2)\\$Q_{{\mathrm{{st}}}}$}},{{(5,1)\\$Q_{{\mathrm{{st}}}}$}},{{(5,1)\\$Q_T$}},{{(5,2)\\$Q_{{\mathrm{{loc}}}}$}},{{(3,2)\\$Q_{{\mathrm{{st}}}}$}},{{(3,2)\\$Q_T$}},{{(5,2)\\$Q_T$}},{{(5,2)\\$Q_{{\mathrm{{loc}}}}$}}}},
  xticklabel style={{font=\fontsize{{5.8}}{{6.4}}\selectfont, text=black, align=center}},
  ylabel={{$I$}},
]
  \fill[black!8] (axis cs:-0.55,0.9) rectangle (axis cs:7.55,1.1);
  \draw[inkLight, densely dotted, line width=0.55pt] (axis cs:-0.55,0) -- (axis cs:7.55,0);
  \draw[inkMid, dashed, line width=0.70pt] (axis cs:-0.55,1) -- (axis cs:7.55,1);
  \draw[black!35, dashed, line width=0.50pt] (axis cs:3.5,-2.0) -- (axis cs:3.5,3.3);
{arrows_a_block}
  \addplot[only marks, mark=*, mark size=2.45pt, mark options={{fill=white, draw=inkMid, line width=0.95pt}}]
    table[x=x, y=i_dir]{{data/fig3a.dat}};
  \addplot[only marks, mark=*, mark size=1.65pt, mark options={{fill=inkBlue, draw=white, line width=0.30pt}}]
    table[x=x, y=i_fb]{{data/fig3a.dat}};
\end{{axis}}
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (27.4, 4.0) {{Burgers}};
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (61.2, 4.0) {{Allen--Cahn}};

% ==================== PANEL b ====================
\node[paneltitle] at (85.0, 61.2) {{\ntag{{b}}Panel B ($3$-seed): $I_{{\mathrm{{NN}}}}^{{(1,2)}},\;I_{{K_t}}$}};
\node[keytxt] at (125.0, 56.6) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkMid,fill=white,line width=0.85pt] (0,0) circle[radius=0.68mm];}} $I_{{\mathrm{{NN}}}}^{{(1)}}$\hspace{{2.6mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkBlue,draw=white,line width=0.25pt] (-0.65mm,-0.65mm) rectangle (0.65mm,0.65mm);}} $I_{{\mathrm{{NN}}}}^{{(2)}}$\hspace{{2.6mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkDark,draw=white,line width=0.25pt] (0,0.75mm)--(-0.75mm,-0.55mm)--(0.75mm,-0.55mm)--cycle;}} $I_{{K_t}}$\hspace{{2.8mm}}%
  \tikz[baseline=-0.4ex]{{\fill[black!12,draw=inkMid,line width=0.25pt] (0,0) rectangle (2.8mm,1.8mm);\draw[inkMid,dashed,line width=0.6pt] (0,0.9mm)--(2.8mm,0.9mm);}} $I=1\pm 0.1$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(94.2mm,13.5mm)}}, anchor=south west, width=68.5mm, height=39.5mm,
  enlarge x limits=false,
  xmin=-0.55, xmax=7.55,
  ymin=-5.85, ymax=2.85,
  ytick={{-5,-4,-3,-2,-1,0,1,2}},
  xtick={{0,1,2,3,4,5,6,7}},
  xticklabels={{Int U\\$Q_{{\mathrm{{st}}}}$,Int SE\\$Q_{{\mathrm{{st}}}}$,Int SE\\$Q_T$,Int SE\\$Q_{{\mathrm{{loc}}}}$,Bnd U\\$Q_{{\mathrm{{st}}}}$,Bnd SE\\$Q_{{\mathrm{{st}}}}$,Bnd SE\\$Q_T$,Bnd SE\\$Q_{{\mathrm{{loc}}}}$}},
  xticklabel style={{font=\fontsize{{5.8}}{{6.4}}\selectfont, text=black, align=center}},
  ylabel={{$I$}},
]
  \fill[black!8] (axis cs:-0.55,0.9) rectangle (axis cs:7.55,1.1);
  \draw[inkLight, densely dotted, line width=0.55pt] (axis cs:-0.55,0) -- (axis cs:7.55,0);
  \draw[inkMid, dashed, line width=0.70pt] (axis cs:-0.55,1) -- (axis cs:7.55,1);
  \draw[black!35, dashed, line width=0.50pt] (axis cs:3.5,-5.85) -- (axis cs:3.5,2.85);
{stems_b_block}
  \addplot[only marks, mark=*, mark size=1.8pt, mark options={{fill=white, draw=inkMid, line width=0.85pt}}]
    table[x expr=\thisrow{{x}}-0.22, y=i1]{{data/fig3b.dat}};
  \addplot[only marks, mark=square*, mark size=1.7pt, mark options={{fill=inkBlue, draw=white, line width=0.30pt}}]
    table[x=x, y=i2]{{data/fig3b.dat}};
  \addplot[only marks, mark=triangle*, mark size=2.0pt, mark options={{fill=inkDark, draw=white, line width=0.30pt}}]
    table[x expr=\thisrow{{x}}+0.22, y=ikt]{{data/fig3b.dat}};
{ann_b_block}
\end{{axis}}
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (111.3, 4.0) {{Int}};
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (145.6, 4.0) {{Bnd}};
""" + _FOOTER
    (OUT_DIR / "fig3_dwr_3way_audit.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 4: Allen-Cahn Pareto frontier & 64x64 effectivities (165.1 x 63.0 mm)
# ---------------------------------------------------------------------------
def build_fig4() -> None:
    H = 63.0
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
         ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["std"], "inkBlue", "inkMid!70", "white", "inkBlue", "0.90pt", "*", "2.25pt"),
        (ac16["Bnd_eps0.04_sig0.25"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac16["Bnd_eps0.04_sig0.25"]["Q_st"]["summary"]["I_Kt"]["std"], "inkBlue", "inkMid!70", "white", "inkBlue", "0.90pt", "*", "2.25pt"),
        (ac13["Bnd_eps0.04_sig0.25"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac13["Bnd_eps0.04_sig0.25"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["std"], "inkBlue", "inkMid!70", "white", "inkBlue", "0.90pt", "*", "2.25pt"),
        (ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["mean"],
         ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["std"], "inkDark", "inkDark!80", "inkDark", "white", "0.35pt", "square*", "2.1pt"),
        (ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["mean"],
         ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["std"], "inkDark", "inkMid!70", "white", "inkDark", "0.90pt", "square*", "2.1pt"),
    ]

    bar_plots = []
    for idx, (v, e, _col, scol, mfill, mdraw, mlw, mk, ms) in enumerate(bars):
        bar_plots.append(
            rf"  \draw[{scol}, line width=1.10pt] (axis cs:{idx},0) -- (axis cs:{idx},{v:.6f});"
        )
        bar_plots.append(
            rf"  \addplot[only marks, mark={mk}, mark size={ms}, mark options={{fill={mfill}, draw={mdraw}, line width={mlw}}}, error bars/.cd, y dir=both, y explicit] coordinates {{({idx},{v:.6f}) +- (0,{e:.6f})}};"
        )
        bar_plots.append(
            rf"  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=south, fill=white, fill opacity=0.85, text opacity=1, inner sep=0.4pt] at (axis cs:{idx},{v+e+0.032:.4f}) {{{v:.3f}}};"
        )
    bar_block = "\n".join(bar_plots)

    tex = _preamble(H) + rf"""
% ==================== PANEL a ====================
\node[paneltitle] at (2.0, 60.2) {{\ntag{{a}}Pareto ($t_{{\mathrm{{train}}}}$ vs.\ $\mathrm{{Err}}(Q_{{\mathrm{{st}}}})$)}};
\node[keytxt] at (42.2, 55.6) {{%
  \tikz[baseline=-0.4ex]{{\fill[inkBlue,draw=white,line width=0.25pt] (0,0) circle[radius=0.85mm];}} $(5,1)$\hspace{{2.2mm}}%
  \tikz[baseline=-0.4ex]{{\fill[inkMid,draw=white,line width=0.25pt] (-0.75mm,-0.75mm) rectangle (0.75mm,0.75mm);}} $(3,2)$\hspace{{2.2mm}}%
  \tikz[baseline=-0.4ex]{{\fill[inkDark,draw=white,line width=0.25pt] (0,0.85mm)--(-0.85mm,-0.65mm)--(0.85mm,-0.65mm)--cycle;}} $(5,2)$\hspace{{2.8mm}}%
  \tikz[baseline=-0.4ex]{{\fill[black!75] (0,0) circle[radius=0.72mm];}} Int\hspace{{2.0mm}}%
  \tikz[baseline=-0.4ex]{{\draw[black!75,fill=white,line width=0.65pt] (0,0) circle[radius=0.72mm];}} Bnd%
}};

\begin{{axis}}[
  jcpopen,
  at={{(11.8mm,10.5mm)}}, anchor=south west, width=65.5mm, height=41.5mm,
  xmin=12, xmax=268,
  ymin=0.010, ymax=0.160,
  xtick={{50,100,150,200,250}},
  ytick={{0.02,0.05,0.08,0.11,0.14}},
  yticklabels={{0.02,0.05,0.08,0.11,0.14}},
  xlabel={{$t_{{\mathrm{{train}}}}$ (s)}},
  ylabel={{$\mathrm{{Err}}(Q_{{\mathrm{{st}}}})$}},
]
  % Pareto reference segment (Int (5,1) -> Int (5,2))
  \draw[inkMid, dashed, line width=0.70pt] (axis cs:{t51-3.5:.2f},{i51:.5f}) -- (axis cs:{t52-3.5:.2f},{i52:.5f});
  % Vertical dotted connectors per config
  \draw[inkBlue, densely dotted, line width=0.80pt] (axis cs:{t51-3.5:.2f},{i51:.5f}) -- (axis cs:{t51+3.5:.2f},{b51:.5f});
  \draw[inkMid,  densely dotted, line width=0.80pt] (axis cs:{t32-3.5:.2f},{i32:.5f}) -- (axis cs:{t32+3.5:.2f},{b32:.5f});
  \draw[inkDark, densely dotted, line width=0.80pt] (axis cs:{t52-3.5:.2f},{i52:.5f}) -- (axis cs:{t52+3.5:.2f},{b52:.5f});

  % Markers: Int (filled), Bnd (white-filled thick edge)
  \addplot[only marks, mark=*, mark size=2.3pt, mark options={{fill=inkBlue, draw=white, line width=0.35pt}}]
    coordinates {{({t51-3.5:.2f},{i51:.5f})}};
  \addplot[only marks, mark=*, mark size=2.3pt, mark options={{fill=white, draw=inkBlue, line width=1.00pt}}]
    coordinates {{({t51+3.5:.2f},{b51:.5f})}};

  \addplot[only marks, mark=square*, mark size=2.2pt, mark options={{fill=inkMid, draw=white, line width=0.35pt}}]
    coordinates {{({t32-3.5:.2f},{i32:.5f})}};
  \addplot[only marks, mark=square*, mark size=2.2pt, mark options={{fill=white, draw=inkMid, line width=1.00pt}}]
    coordinates {{({t32+3.5:.2f},{b32:.5f})}};

  \addplot[only marks, mark=triangle*, mark size=2.7pt, mark options={{fill=inkDark, draw=white, line width=0.35pt}}]
    coordinates {{({t52-3.5:.2f},{i52:.5f})}};
  \addplot[only marks, mark=triangle*, mark size=2.7pt, mark options={{fill=white, draw=inkDark, line width=1.00pt}}]
    coordinates {{({t52+3.5:.2f},{b52:.5f})}};

  % Direct pure-math config labels (no enclosing box, pure black)
  \node[font=\fontsize{{6.0}}{{6.4}}\selectfont\bfseries, text=black, anchor=west]
    at (axis cs:{t51+7.0:.2f},{b51+0.008:.5f}) {{$(5,1),\;J=16$}};
  \node[font=\fontsize{{6.0}}{{6.4}}\selectfont, text=black, anchor=west]
    at (axis cs:{t32+8.0:.2f},{b32+0.002:.5f}) {{$(3,2),\;J=55$}};
  \node[font=\fontsize{{6.0}}{{6.4}}\selectfont, text=black, anchor=east]
    at (axis cs:{t52-6.0:.2f},{b52+0.010:.5f}) {{$(5,2),\;J=136$}};

  % Open-canvas horizontal speedup dimension arrow anchored at exact unjittered means t51, t52
  \draw[{{Stealth[length=1.7mm,width=1.1mm]}}-{{Stealth[length=1.7mm,width=1.1mm]}}, inkBlue, line width=0.78pt]
    (axis cs:{t51:.2f},0.068) -- (axis cs:{t52:.2f},0.068)
    node[midway, fill=white, inner sep=1.1pt, font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black]
    {{${speed_ratio:.1f}\times$}};
  \draw[inkBlue, densely dotted, line width=0.48pt]
    (axis cs:{t51:.2f},{b51+0.004:.5f}) -- (axis cs:{t51:.2f},0.072);
  \draw[inkBlue, densely dotted, line width=0.48pt]
    (axis cs:{t52:.2f},{b52+0.004:.5f}) -- (axis cs:{t52:.2f},0.072);

  % Pareto optimality corner cue
  \node[font=\fontsize{{5.9}}{{6.2}}\selectfont, text=black, anchor=south west, inner sep=0.5pt]
    at (axis cs:14,0.012) {{$\swarrow\;\mathrm{{Pareto}}$}};
\end{{axis}}

% ==================== PANEL b ====================
\node[paneltitle] at (85.0, 60.2) {{\ntag{{b}}$N_x=N_t=64$ ($I_{{K_t}},\;I_P$)}};
\node[keytxt] at (126.5, 55.6) {{%
  \tikz[baseline=-0.35ex]{{\fill[inkBlue,draw=white,line width=0.25pt] (0,0) circle[radius=0.78mm];}} Int $I_{{K_t}}$\hspace{{2.2mm}}%
  \tikz[baseline=-0.35ex]{{\draw[inkBlue,fill=white,line width=0.85pt] (0,0) circle[radius=0.72mm];}} Bnd $I_{{K_t}}$\hspace{{2.2mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkDark,draw=white,line width=0.25pt] (-0.70mm,-0.70mm) rectangle (0.70mm,0.70mm);}} Int $I_P$\hspace{{2.2mm}}%
  \tikz[baseline=-0.35ex]{{\draw[inkDark,fill=white,line width=0.85pt] (-0.65mm,-0.65mm) rectangle (0.65mm,0.65mm);}} Bnd $I_P$\hspace{{2.2mm}}%
  \tikz[baseline=-0.4ex]{{\fill[black!12,draw=inkMid,line width=0.25pt] (0,0) rectangle (2.6mm,1.8mm);\draw[inkMid,dashed,line width=0.6pt] (0,0.9mm)--(2.6mm,0.9mm);}} $I=1\pm 0.1$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(94.2mm,12.2mm)}}, anchor=south west, width=68.5mm, height=40.0mm,
  enlarge x limits=false,
  xmin=-0.65, xmax=7.65,
  ymin=0.0, ymax=1.28,
  ytick={{0,0.2,0.4,0.6,0.8,1.0,1.2}},
  xtick={{0,1,2,3,4,5,6,7}},
  xticklabels={{{{Int\\(5,1)\\$I_{{K_t}}$}},{{Int\\(3,2)\\$I_{{K_t}}$}},{{Int\\(5,2)\\$I_{{K_t}}$}},{{Bnd\\(5,1)\\$I_{{K_t}}$}},{{Bnd\\(3,2)\\$I_{{K_t}}$}},{{Bnd\\(5,2)\\$I_{{K_t}}$}},{{Int\\(5,1)\\$I_P$}},{{Bnd\\(5,1)\\$I_P$}}}},
  xticklabel style={{font=\fontsize{{5.9}}{{6.5}}\selectfont, text=black, align=center}},
  ylabel={{$I\;(Q_{{\mathrm{{st}}}})$}},
  error bars/error bar style={{black!85, line width=0.52pt}},
  error bars/error mark options={{rotate=90, mark size=1.4pt, line width=0.52pt}},
]
  \fill[black!8] (axis cs:-0.65,0.9) rectangle (axis cs:7.65,1.1);
  \draw[inkMid, dashed, line width=0.70pt] (axis cs:-0.65,1.0) -- (axis cs:7.65,1.0);
  \draw[black!35, dashed, line width=0.50pt] (axis cs:5.5,0.0) -- (axis cs:5.5,1.28);
{bar_block}
\end{{axis}}
""" + _FOOTER
    (OUT_DIR / "fig4_allencahn_work_precision.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 5: OUU dot-stem suboptimality & amortization crossover (165.1 x 63.0 mm)
# ---------------------------------------------------------------------------
def build_fig5() -> None:
    H = 63.0
    s23 = _load_json("summary_s23_ouu_certified_v3.json")
    camps = ["part_d3", "part_d6", "part_joint_8d"]
    m_p1 = [s23[c]["methods"]["pi_wce_p1"]["summary"]["subopt_mean"]["mean"] * 1e3 for c in camps]
    m_p2 = [s23[c]["methods"]["pi_wce_p2"]["summary"]["subopt_mean"]["mean"] * 1e3 for c in camps]
    m_sup = [s23[c]["methods"]["supervised_fair_N256"]["summary"]["subopt_mean"]["mean"] * 1e3 for c in camps]
    write_pgfplots_dat(DATA_DIR / "fig5a.dat", {
        "x": [0, 1, 2], "p1": m_p1, "p2": m_p2, "sup": m_sup,
    })

    stems_a = []
    lbl_a = []
    for i, (v1, v2, v3) in enumerate(zip(m_p1, m_p2, m_sup)):
        stems_a.append(rf"  \draw[inkLight, line width=1.00pt] (axis cs:{i-0.21:.2f},0) -- (axis cs:{i-0.21:.2f},{v1:.5f});")
        stems_a.append(rf"  \draw[inkBlue,  line width=1.15pt] (axis cs:{i:.2f},0) -- (axis cs:{i:.2f},{v2:.5f});")
        stems_a.append(rf"  \draw[inkMid,   line width=1.00pt] (axis cs:{i+0.21:.2f},0) -- (axis cs:{i+0.21:.2f},{v3:.5f});")
        lbl_a.append(rf"  \node[font=\fontsize{{5.9}}{{6.2}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:{i-0.21:.2f},{v1+0.12:.3f}) {{{v1:.2f}}};")
        lbl_a.append(rf"  \node[font=\fontsize{{5.9}}{{6.2}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:{i:.2f},{v2+0.12:.3f}) {{{v2:.2f}}};")
        lbl_a.append(rf"  \node[font=\fontsize{{5.9}}{{6.2}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:{i+0.21:.2f},{v3+0.12:.3f}) {{{v3:.2f}}};")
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
\node[paneltitle] at (2.0, 60.2) {{\ntag{{a}}OUU $\Delta\mathcal{{R}}$ ($3$-seed)}};
\node[keytxt] at (43.0, 55.6) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkDark,fill=white,line width=0.85pt] (0,0) circle[radius=0.68mm];}} $(5,1)$\hspace{{3.0mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkBlue,draw=white,line width=0.25pt] (-0.65mm,-0.65mm) rectangle (0.65mm,0.65mm);}} $(5,2)$\hspace{{3.0mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkDark,draw=white,line width=0.25pt] (0,0.78mm)--(-0.78mm,-0.58mm)--(0.78mm,-0.58mm)--cycle;}} Sup.\,$N=256$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(11.0mm,10.8mm)}}, anchor=south west, width=66.5mm, height=41.2mm,
  enlarge x limits=false,
  xmin=-0.52, xmax=2.52,
  ymin=0.0, ymax=4.55,
  ytick={{0,1,2,3,4}},
  xtick={{0,1,2}},
  xticklabels={{$d_a=3$\\($60$\,q),$d_a=6$\\($20$\,q),$8$D\\($24$\,q)}},
  xticklabel style={{font=\fontsize{{6.4}}{{7.0}}\selectfont, text=black, align=center}},
  ylabel={{$\Delta\mathcal{{R}}\;(\times 10^{{-3}})$}},
]
  \draw[black!22, densely dotted, line width=0.45pt] (axis cs:0.50,0.0) -- (axis cs:0.50,4.55);
  \draw[black!22, densely dotted, line width=0.45pt] (axis cs:1.50,0.0) -- (axis cs:1.50,4.55);
{stems_a_block}
  \addplot[only marks, mark=*, mark size=2.10pt, mark options={{fill=white, draw=inkDark, line width=0.85pt}}]
    table[x expr=\thisrow{{x}}-0.21, y=p1]{{data/fig5a.dat}};
  \addplot[only marks, mark=square*, mark size=2.00pt, mark options={{fill=inkBlue, draw=white, line width=0.32pt}}]
    table[x=x, y=p2]{{data/fig5a.dat}};
  \addplot[only marks, mark=triangle*, mark size=2.35pt, mark options={{fill=inkDark, draw=white, line width=0.32pt}}]
    table[x expr=\thisrow{{x}}+0.21, y=sup]{{data/fig5a.dat}};
{lbl_a_block}
\end{{axis}}

% ==================== PANEL b (Exact amortization crossover curves) ====================
\node[paneltitle] at (85.0, 60.2) {{\ntag{{b}}$t_{{\mathrm{{wall}}}}(q)=t_{{\mathrm{{off}}}}+q\,t_{{\mathrm{{on}}}}$ ($d_a=3$, T4)}};

\begin{{axis}}[
  jcpopen,
  at={{(94.8mm,10.8mm)}}, anchor=south west, width=67.8mm, height=44.6mm,
  enlarge x limits=false,
  xmin=0, xmax=76,
  ymin=0, ymax=500,
  xtick={{0,15,30,45,60,75}},
  ytick={{0,100,200,300,400}},
  xlabel={{Queries $q$}},
  ylabel={{$t_{{\mathrm{{wall}}}}(q)\;\mathrm{{(s)}}$}},
]
  % Shaded savings region where PI-WCE (5,2) beats Adj-WCE
  \addplot[fill=inkBlue, fill opacity=0.07, draw=none] table[x=x, y=y]{{data/fig5b_win.dat}} -- cycle;

  % Vertical reference line at benchmark horizon q = 60
  \draw[black!35, dashed, line width=0.50pt] (axis cs:60,0) -- (axis cs:60,485);
  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=south, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.4pt]
    at (axis cs:60,432) {{$q=60$}};

  % Vertical dotted drop guides to exact break-even q*
  \draw[inkBlue, densely dotted, line width=0.60pt] (axis cs:{be_adj:.3f},0) -- (axis cs:{be_adj:.3f},{t_be_adj:.2f});
  \draw[inkDark, densely dotted, line width=0.60pt] (axis cs:{alg1_be_adj:.3f},0) -- (axis cs:{alg1_be_adj:.3f},{t_be_alg1:.2f});

  % Exact linear wall-clock curves
  \addplot[inkMid,  dashed, line width=0.90pt] table[x=q, y=ad]{{data/fig5b_curves.dat}};
  \addplot[inkRust, line width=1.05pt] table[x=q, y=adj]{{data/fig5b_curves.dat}};
  \addplot[inkDark, densely dotted, line width=0.95pt] table[x=q, y=alg1]{{data/fig5b_curves.dat}};
  \addplot[inkBlue, line width=1.30pt] table[x=q, y=p2]{{data/fig5b_curves.dat}};
  \addplot[inkMid,  line width=0.90pt] table[x=q, y=sup]{{data/fig5b_curves.dat}};

  % Dots at q = 60 benchmark slice
  \addplot[only marks, mark=*, mark size=1.45pt, mark options={{fill=inkMid,  draw=white, line width=0.28pt}}] coordinates {{(60,{ad_tot:.2f})}};
  \addplot[only marks, mark=*, mark size=1.45pt, mark options={{fill=inkRust, draw=white, line width=0.28pt}}] coordinates {{(60,{adj_tot:.2f})}};
  \addplot[only marks, mark=*, mark size=1.55pt, mark options={{fill=inkBlue, draw=white, line width=0.28pt}}] coordinates {{(60,{p2_off+p2_on:.2f})}};
  \addplot[only marks, mark=*, mark size=1.45pt, mark options={{fill=inkMid,  draw=white, line width=0.28pt}}] coordinates {{(60,{sup_off+sup_on:.2f})}};

  % Exact geometric crossover intersection markers
  \addplot[only marks, mark=*, mark size=2.30pt, mark options={{fill=inkBlue, draw=white, line width=0.55pt}}]
    coordinates {{({be_adj:.3f},{t_be_adj:.2f})}};
  \addplot[only marks, mark=diamond*, mark size=2.55pt, mark options={{fill=inkDark, draw=white, line width=0.50pt}}]
    coordinates {{({alg1_be_adj:.3f},{t_be_alg1:.2f})}};

  % Direct pure-math curve labels (zero legend box, zero overlap)
  \node[font=\fontsize{{5.9}}{{6.2}}\selectfont, text=black, anchor=south east, inner sep=0.6pt]
    at (axis cs:58.5,392) {{AD-WCE}};
  \node[font=\fontsize{{5.9}}{{6.2}}\selectfont, text=black, anchor=north west, inner sep=0.6pt]
    at (axis cs:20.0,104) {{Adj-WCE}};
  \node[font=\fontsize{{5.9}}{{6.2}}\selectfont, text=black, anchor=south west, inner sep=0.6pt]
    at (axis cs:2.0,308) {{Alg.\,1}};
  \node[font=\fontsize{{5.9}}{{6.2}}\selectfont, text=black, anchor=north west, inner sep=0.6pt]
    at (axis cs:2.0,226) {{PI-WCE $(5,2)$}};
  \node[font=\fontsize{{5.9}}{{6.2}}\selectfont, text=black, anchor=south west, inner sep=0.6pt]
    at (axis cs:2.0,68) {{Sup.\,$N=256$}};

  % Crossover labels
  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont, text=black, anchor=east, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.6pt]
    at (axis cs:{be_adj-1.8:.2f},186) {{$q^*_{{\mathrm{{Adj}}}}={be_adj:.1f}$}};
  \node[font=\fontsize{{5.8}}{{6.7}}\selectfont, text=black, anchor=west, align=left, fill=white, fill opacity=0.88, text opacity=1, inner sep=0.6pt]
    at (axis cs:{alg1_be_adj+1.3:.2f},186) {{$q^*_{{\mathrm{{Alg.\,1}}}}$\\$={alg1_be_adj:.1f}$}};

  % Plain math summary in clean upper-left pocket (no vertical bar)
  \node[font=\fontsize{{5.9}}{{6.9}}\selectfont, text=black, align=left, anchor=north west, inner sep=1.0pt]
    at (axis cs:3.0,482) {{${spd_adj:.1f}\times\;\mathrm{{vs.\;Adj}}$\\$\varepsilon_{{\mathrm{{MC}}}}={mc_s:.2f}\%$}};
\end{{axis}}
""" + _FOOTER
    (OUT_DIR / "fig5_ouu_amortization.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 6: Compressive Peclet gate & interior calibration (165.1 x 58.0 mm)
# ---------------------------------------------------------------------------
def build_fig6() -> None:
    H = 58.0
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
        "fixed": [
            s7["part_s7b_burgers_t2"]["schemes"]["signed_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s7["part_s7b_burgers_t2"]["schemes"]["signed_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s6[s6_key]["schemes"]["signed_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s6[s6_key]["schemes"]["signed_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
        "surr": [
            s8a["part_s8a_burgers_1d_t2"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s8a["part_s8a_burgers_1d_t2"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s8a["part_s8b_burgers_2d"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s8a["part_s8b_burgers_2d"]["schemes"]["activity_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
        "icpe": [
            s8b["part_s8a_burgers_1d_t2"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_int]["summary"]["e_var_vs_wce"]["mean"],
            s8b["part_s8a_burgers_1d_t2"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_int]["summary"]["err_Q_T_vs_wce"]["mean"],
            s8b["part_s8b_burgers_2d"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["e_var"]["mean"],
            s8b["part_s8b_burgers_2d"]["schemes"]["ic_peclet_gated_comp_energy"]["regimes"][r_2d_int]["summary"]["rel_err_Q_st"]["mean"],
        ],
    }
    write_pgfplots_dat(DATA_DIR / "fig6b.dat", cols)

    offsets = [-0.255, -0.085, 0.085, 0.255]
    series = ["unif", "fixed", "surr", "icpe"]
    scols = ["inkLight", "inkMid", "inkDark", "inkBlue"]
    stems_b = []
    lbl_b = []
    for i in range(4):
        for off, key, col in zip(offsets, series, scols):
            v = cols[key][i]
            stems_b.append(rf"  \draw[{col}, line width=1.05pt] (axis cs:{i+off:.3f},0) -- (axis cs:{i+off:.3f},{v:.5f});")
            lbl_b.append(rf"  \node[valtop] at (axis cs:{i+off:.3f},{v+0.015:.4f}) {{{f'{v:.2f}'.lstrip('0')}}};")
    stems_b_block = "\n".join(stems_b)
    lbl_b_block = "\n".join(lbl_b)

    tex = _preamble(H) + rf"""
% ==================== PANEL a ====================
\node[paneltitle] at (2.0, 55.4) {{\ntag{{a}}$c_{{\mathrm{{eff}}}}(t)/c$ ($T=2$)}};
\node[keytxt, align=center] at (42.5, 49.6) {{%
  \tikz[baseline=-0.3ex]{{\draw[inkRust,line width=1.05pt] (0,0)--(3.0mm,0);}} Bnd ($\nu=0.02$): IC\hspace{{3.0mm}}%
  \tikz[baseline=-0.3ex]{{\draw[inkRust!65,dashed,line width=0.90pt] (0,0)--(3.0mm,0);}} Bnd: surr.\\[0.5mm]%
  \tikz[baseline=-0.3ex]{{\draw[inkBlue,line width=1.05pt] (0,0)--(3.0mm,0);}} Int ($\nu=0.05$): IC\hspace{{3.5mm}}%
  \tikz[baseline=-0.3ex]{{\draw[inkBlue!65,dashed,line width=0.90pt] (0,0)--(3.0mm,0);}} Int: surr.%
}};

\begin{{axis}}[
  jcpopen,
  at={{(11.4mm,9.6mm)}}, anchor=south west, width=65.2mm, height=35.5mm,
  enlarge x limits=false,
  xmin=0.0, xmax=2.0,
  ymin=-0.02, ymax=1.04,
  xtick={{0.0,0.5,1.0,1.5,2.0}},
  ytick={{0.0,0.2,0.4,0.6,0.8,1.0}},
  xlabel={{$t$}},
  ylabel={{$c_{{\mathrm{{eff}}}}(t)/c$}},
]
  \addplot[fill=black!6, draw=none] table[x=x, y=y]{{data/fig6a_band.dat}} -- cycle;
  \addplot[inkRust,    line width=1.05pt] table[x=t, y=bnd_ic]{{data/fig6a.dat}};
  \addplot[inkRust!65, dashed, line width=0.90pt] table[x=t, y=bnd_sr]{{data/fig6a.dat}};
  \addplot[inkBlue,    line width=1.05pt] table[x=t, y=int_ic]{{data/fig6a.dat}};
  \addplot[inkBlue!65, dashed, line width=0.90pt] table[x=t, y=int_sr]{{data/fig6a.dat}};

  \draw[-{{Stealth[length=1.9mm,width=1.2mm]}}, black!80, line width=0.70pt]
    (axis cs:0.99,0.29) -- (axis cs:0.75,0.45);
  \node[font=\fontsize{{6.2}}{{6.6}}\selectfont, text=black, anchor=west]
    at (axis cs:1.01,0.27) {{$\mathrm{{Pe}}_{{\mathrm{{surr}}}}(t)\downarrow 0$}};
\end{{axis}}

% ==================== PANEL b (minimalist grouped lollipop) ====================
\node[paneltitle] at (85.0, 55.4) {{\ntag{{b}}Diffusive interior ($3$-seed)}};
\node[keytxt, align=center] at (126.5, 49.6) {{%
  \tikz[baseline=-0.35ex]{{\draw[inkMid,fill=white,line width=0.85pt] (0,0) circle[radius=0.66mm];}} Unif\hspace{{4.4mm}}%
  \tikz[baseline=-0.35ex]{{\draw[inkDark,fill=white,line width=0.85pt] (-0.58mm,-0.58mm) rectangle (0.58mm,0.58mm);}} Fixed-$c$\\[0.5mm]%
  \tikz[baseline=-0.35ex]{{\fill[inkDark,draw=white,line width=0.25pt] (0,0.78mm)--(0.68mm,0)--(0,-0.78mm)--(-0.68mm,0)--cycle;}} Surr-Gate\hspace{{2.6mm}}%
  \tikz[baseline=-0.35ex]{{\fill[inkBlue,draw=white,line width=0.25pt] (0,0.78mm)--(-0.78mm,-0.56mm)--(0.78mm,-0.56mm)--cycle;}} IC-Pe-Gate%
}};

\begin{{axis}}[
  jcpbar,
  at={{(94.6mm,9.6mm)}}, anchor=south west, width=68.0mm, height=35.5mm,
  enlarge x limits=false,
  xmin=-0.52, xmax=3.52,
  ymin=0.0, ymax=0.380,
  ytick={{0.0,0.1,0.2,0.3}},
  xtick={{0,1,2,3}},
  xticklabels={{1D Int\\$e_{{\mathrm{{var}}}}$,1D Int\\$\mathrm{{Err}}(Q_T)$,2D Int\\$e_{{\mathrm{{var}}}}$,2D Int\\$\mathrm{{Err}}(Q_{{\mathrm{{st}}}})$}},
  xticklabel style={{font=\fontsize{{6.0}}{{6.6}}\selectfont, text=black, align=center}},
  ylabel={{$\mathrm{{Err}}$}},
]
  \draw[black!20, densely dotted, line width=0.45pt] (axis cs:0.50,0.0) -- (axis cs:0.50,0.380);
  \draw[black!20, densely dotted, line width=0.45pt] (axis cs:1.50,0.0) -- (axis cs:1.50,0.380);
  \draw[black!20, densely dotted, line width=0.45pt] (axis cs:2.50,0.0) -- (axis cs:2.50,0.380);
{stems_b_block}
  \addplot[only marks, mark=*, mark size=1.90pt, mark options={{fill=white, draw=inkMid, line width=0.85pt}}]
    table[x expr=\thisrow{{x}}-0.255, y=unif]{{data/fig6b.dat}};
  \addplot[only marks, mark=square*, mark size=1.75pt, mark options={{fill=white, draw=inkDark, line width=0.85pt}}]
    table[x expr=\thisrow{{x}}-0.085, y=fixed]{{data/fig6b.dat}};
  \addplot[only marks, mark=diamond*, mark size=2.30pt, mark options={{fill=inkDark, draw=white, line width=0.30pt}}]
    table[x expr=\thisrow{{x}}+0.085, y=surr]{{data/fig6b.dat}};
  \addplot[only marks, mark=triangle*, mark size=2.25pt, mark options={{fill=inkBlue, draw=white, line width=0.30pt}}]
    table[x expr=\thisrow{{x}}+0.255, y=icpe]{{data/fig6b.dat}};
{lbl_b_block}
\end{{axis}}
""" + _FOOTER
    (OUT_DIR / "fig6_activity_gate_t2.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 7: Hybrid PGFPlots 2x4 physical fields (165.1 x 79.0 mm)
# ---------------------------------------------------------------------------
def _save_borderless_field(path: Path, arr: np.ndarray, cmap: str, vmin: float, vmax: float, contours: tuple | None = None, vcenter: float | None = None) -> None:
    fig = plt.figure(figsize=(2.0, 2.0), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    if vcenter is not None:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
        ax.imshow(arr.T, origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap=cmap, norm=norm, aspect="auto")
    else:
        ax.imshow(arr.T, origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    if contours is not None:
        bxx, byy, comp_div, levels = contours
        ax.contour(bxx, byy, comp_div, levels=levels, colors="white", linewidths=0.95, alpha=0.94)
    ax.set_axis_off()
    fig.savefig(path, dpi=300, format="png", pad_inches=0.0)
    plt.close(fig)


def _save_borderless_cbar(path: Path, cmap: str, vmin: float, vmax: float, vcenter: float | None = None) -> None:
    grad = np.linspace(vmin, vmax, 256).reshape(-1, 1)
    fig = plt.figure(figsize=(0.18, 2.0), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    if vcenter is not None:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
        ax.imshow(grad, origin="lower", cmap=cmap, norm=norm, aspect="auto")
    else:
        ax.imshow(grad, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_axis_off()
    fig.savefig(path, dpi=300, format="png", pad_inches=0.0)
    plt.close(fig)


def build_fig7() -> None:
    H = 79.0
    d = np.load(FROZEN / "fields_2d_fig7.npz")
    bx, by = d["b_x"], d["b_y"]
    u_bar = d["b_u_mean_ref"]
    comp_div = d["b_comp_div"]
    v_ref = d["b_var_ref"]
    err_uni = d["b_var_uniform"] - v_ref
    err_icpe = d["b_var_ic_pe_eng"] - v_ref

    u0_ac = d["a_u0_ref"]
    d22_xy = d["a_d22_xy"]
    ac_e22 = np.abs(d["a_var_c22"] - d["a_var_c24"])
    ac_e23 = np.abs(d["a_var_c23"] - d["a_var_c24"])

    vmax_b = float(max(np.abs(err_uni).max(), np.abs(err_icpe).max(), 1e-8))
    vmax_a = float(max(ac_e22.max(), ac_e23.max(), 1e-10))
    d22_max = float(d22_xy.max())

    contours = None
    if float(comp_div.max()) > 1e-6:
        dx_b, dy_b = 1.0 / len(bx), 1.0 / len(by)
        bxx, byy = np.meshgrid((np.arange(len(bx)) + 0.5) * dx_b, (np.arange(len(by)) + 0.5) * dy_b, indexing="ij")
        levels = np.linspace(float(comp_div.max()) * 0.35, float(comp_div.max()) * 0.85, 3)
        contours = (bxx, byy, comp_div, levels)

    panels = [
        ("a", u_bar,    "cividis",  float(u_bar.min()),  float(u_bar.max()),  contours, None,
         r"\ntags{a}$\bar{u},\,(-\nabla\!\cdot\!\mathbf{F}')_+$", [0.90, 0.98, 1.06, 1.14], ["0.90","0.98","1.06","1.14"], ""),
        ("b", v_ref,    "cividis",  float(v_ref.min()),  float(v_ref.max()),  None,     None,
         r"\ntags{b}$\mathrm{Var}_{\mathrm{ref}}$", [0.04, 0.08, 0.12, 0.15], ["0.04","0.08","0.12","0.15"], ""),
        ("c", err_uni,  "RdBu_r",   -vmax_b,             vmax_b,              None,     None,
         r"\ntags{c}$\Delta\mathrm{Var}_{\mathrm{Unif}}$", [-0.08, -0.04, 0.0, 0.04, 0.08], ["$-0.08$","$-0.04$","0.00","0.04","0.08"], ""),
        ("d", err_icpe, "RdBu_r",   -vmax_b,             vmax_b,              None,     None,
         r"\ntags{d}$\Delta\mathrm{Var}_{\mathrm{IC\text{-}Pe}}$", [-0.08, -0.04, 0.0, 0.04, 0.08], ["$-0.08$","$-0.04$","0.00","0.04","0.08"], ""),
        ("e", u0_ac,    "coolwarm", float(u0_ac.min()),  float(u0_ac.max()),  None,     0.0,
         r"\ntags{e}$u_{\mathbf{0}}$", [-0.6, -0.3, 0.0, 0.25], ["$-0.6$","$-0.3$","0.0","0.25"], ""),
        ("f", d22_xy,   "cividis",  0.0,                 d22_max,             None,     None,
         r"\ntags{f}$D_{2,2}$", [0.0, 2e-3, 4e-3, 6e-3], ["0","2","4","6"], r"$\times 10^{-3}$"),
        ("g", ac_e22,   "cividis",  0.0,                 vmax_a,              None,     None,
         r"\ntags{g}$|\Delta\mathrm{Var}_{2,2}|$", [0.0, 1e-3, 2e-3, 3e-3, 4e-3], ["0","1","2","3","4"], r"$\times 10^{-3}$"),
        ("h", ac_e23,   "cividis",  0.0,                 vmax_a,              None,     None,
         r"\ntags{h}$|\Delta\mathrm{Var}_{2,3}|$", [0.0, 1e-3, 2e-3, 3e-3, 4e-3], ["0","1","2","3","4"], r"$\times 10^{-3}$"),
    ]

    blocks = [
        # Rotated left row headers (clear of y-axis labels)
        r"\node[font=\fontsize{6.8}{7.2}\selectfont\bfseries, text=black, rotate=90, anchor=center] at (2.0, 58.4) {2D Burgers};",
        r"\node[font=\fontsize{6.8}{7.2}\selectfont\bfseries, text=black, rotate=90, anchor=center] at (2.0, 21.8) {2D Allen--Cahn};",
    ]
    pw = 28.4   # panel width & height (mm)
    cw = 2.0    # colorbar width (mm)
    x_cols = [13.2, 53.0, 93.0, 123.6]
    y_rows = [44.2, 7.6]

    for idx, (tag, arr, cmap, vmin, vmax, cont, vcenter, title, yticks, ytlabs, exp_lbl) in enumerate(panels):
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
            rf"\node[font=\fontsize{{5.5}}{{5.9}}\selectfont, text=black, anchor=south west, inner sep=0pt] at ({px+pw+0.4:.2f}, {py+pw+0.65:.2f}) {{{exp_lbl}}};"
            if (has_cb and exp_lbl) else ""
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
  tick label style={{font=\fontsize{{5.6}}{{6.0}}\selectfont, text=black, xshift=-0.4pt}},
]
  \addplot graphics[xmin=0,xmax=1,ymin={vmin:.8g},ymax={vmax:.8g}] {{data/fig7_cb_{tag}.png}};
\end{{axis}}
{exp_node}"""

        blocks.append(rf"""
% Panel ({tag})
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont, text=black, anchor=south]
  at ({t_x:.2f}, {py+pw+0.75:.2f}) {{{title}}};
\begin{{axis}}[
  scale only axis=true,
  at={{({px:.2f}mm,{py:.2f}mm)}}, anchor=south west, width={pw:.2f}mm, height={pw:.2f}mm,
  xmin=0, xmax=1, ymin=0, ymax=1,
  axis on top, axis lines=box,
  axis line style={{black!88, line width=0.45pt}},
  tick align=outside, major tick length=1.4pt,
  tick style={{black!88, line width=0.38pt}},
  tick label style={{font=\fontsize{{5.9}}{{6.3}}\selectfont, text=black}},
  xtick={{0,0.5,1}}, ytick={{0,0.5,1}}, {xtl_opt}, {ytl_opt},{xy_opts}
  every axis x label/.style={{at={{(ticklabel cs:0.5)}}, anchor=north, yshift=-1.2pt, font=\fontsize{{6.8}}{{7.2}}\selectfont, text=black}},
  every axis y label/.style={{at={{(ticklabel cs:0.5)}}, rotate=90, anchor=south, yshift=1.4pt, font=\fontsize{{6.8}}{{7.2}}\selectfont, text=black}},
]
  \addplot graphics[xmin=0,xmax=1,ymin=0,ymax=1] {{data/fig7_panel_{tag}.png}};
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
