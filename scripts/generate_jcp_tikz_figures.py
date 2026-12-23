"""Generate JCP-standard standalone LaTeX/TikZ+PGFPlots figure sources (Figs. 1-7).

All data are loaded verbatim from results/frozen/*.json and results/frozen/fields_2d_fig7.npz.
Outputs:
  paper/figures_tex/fig1_method_schematic.tex .. fig7_physical_fields_2d.tex
  paper/figures_tex/data/*.dat (decoupled PGFPlots tables)
  paper/figures_tex/data/fig7_panel_[a-h].png and fig7_cb_[a-h].png (300-DPI borderless raster layers)

Width standard: jcp_full = 165.1 mm (1:1 physical width for Elsevier cas-sc / JCP).
Typography: mathptmx (Times text + math), pure black labels, Okabe-Ito colorblind-safe palette.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


# Shared JCP standalone preamble (165.1 mm physical width, mathptmx Times, pure black labels)
def _preamble(height_mm: float, width_mm: float = 165.1, extra_pgf: str = "") -> str:
    return rf"""\documentclass[10pt]{{article}}
\usepackage[paperwidth={width_mm:.1f}mm,paperheight={height_mm:.1f}mm,margin=0pt]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{mathptmx,amsmath,amssymb,graphicx,tikz,pgfplots}}
\pgfplotsset{{compat=1.18}}
\usetikzlibrary{{arrows.meta,calc,positioning,patterns,backgrounds,plotmarks}}
\pagestyle{{empty}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\topskip}}{{0pt}}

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

% Okabe-Ito colorblind-safe palette
\definecolor{{jcpNavy}}{{HTML}}{{003F5C}}
\definecolor{{jcpBlue}}{{HTML}}{{0072B2}}
\definecolor{{jcpSky}}{{HTML}}{{56B4E9}}
\definecolor{{jcpVerm}}{{HTML}}{{D55E00}}
\definecolor{{jcpAmber}}{{HTML}}{{E69F00}}
\definecolor{{jcpGreen}}{{HTML}}{{009E73}}
\definecolor{{jcpPurple}}{{HTML}}{{CC79A7}}
\definecolor{{jcpGray}}{{HTML}}{{4D4D4D}}
\definecolor{{jcpLight}}{{HTML}}{{F6F8FA}}
\definecolor{{jcpBlueBg}}{{HTML}}{{EEF5F9}}
\definecolor{{jcpVermBg}}{{HTML}}{{FFF4EB}}
\definecolor{{jcpGreenBg}}{{HTML}}{{EFFAF5}}
\definecolor{{jcpRule}}{{HTML}}{{CBD5E1}}

\pgfplotsset{{
  jcpaxis/.style={{
    scale only axis=true,
    axis lines=box,
    axis on top,
    xtick pos=bottom,
    ytick pos=left,
    axis background/.style={{fill=white}},
    axis line style={{black!88, line width=0.50pt}},
    tick align=inside,
    major tick length=2.0pt,
    minor tick style={{draw=none}},
    tick style={{black!88, line width=0.42pt}},
    tick label style={{font=\fontsize{{6.4}}{{7.0}}\selectfont, text=black}},
    xmajorgrids=false,
    ymajorgrids=true,
    major grid style={{densely dotted, black!18, line width=0.38pt}},
    every axis x label/.style={{at={{(ticklabel cs:0.5)}}, anchor=north, yshift=-1.6pt, font=\fontsize{{7.2}}{{7.8}}\selectfont, text=black}},
    every axis y label/.style={{at={{(ticklabel cs:0.5)}}, rotate=90, anchor=south, yshift=1.8pt, font=\fontsize{{7.2}}{{7.8}}\selectfont, text=black}},
  }},
  jcpopen/.style={{
    jcpaxis,
    axis lines=left,
    axis line style={{black!88, line width=0.52pt, -}},
    tick align=outside,
    major tick length=1.8pt,
    enlarge x limits=0.06,
  }},
  jcpbar/.style={{
    jcpaxis,
    axis x line*=bottom,
    axis y line*=left,
    axis line style={{black!88, line width=0.50pt}},
    tick align=outside,
    major tick length=1.8pt,
    enlarge x limits=0.10,
    x tick style={{draw=none}},
  }},{extra_pgf}
}}

\begin{{document}}
\noindent\begin{{tikzpicture}}[
  x=1mm, y=1mm,
  paneltitle/.style={{font=\fontsize{{7.6}}{{8.2}}\selectfont\bfseries, text=black, anchor=west}},
  keytxt/.style={{font=\fontsize{{6.0}}{{6.5}}\selectfont, text=black, anchor=center}},
  lbl/.style={{font=\fontsize{{6.2}}{{6.8}}\selectfont, text=black, align=center}},
  lbls/.style={{font=\fontsize{{6.0}}{{6.5}}\selectfont, text=black, align=center}},
  valtop/.style={{font=\fontsize{{5.9}}{{6.2}}\selectfont, text=black, anchor=west, rotate=90, inner sep=0.4pt}},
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
# Figure 1: Pure TikZ + PGFPlots two-panel schematic (165.1 x 64.0 mm)
# ---------------------------------------------------------------------------
def build_fig1() -> None:
    H = 64.0
    xs = np.linspace(0.0, 1.0, 180)
    u_prof = 0.42 + 0.24 * np.sin(2.0 * np.pi * (xs - 0.10)) - 0.14 * np.tanh(11.0 * (xs - 0.50))
    u_min, u_max = float(u_prof.min()) - 0.08, float(u_prof.max()) + 0.36
    u_norm = (u_prof - u_min) / (u_max - u_min)
    write_pgfplots_dat(DATA_DIR / "fig1_burgers_profile.dat", {"x": xs, "u": u_norm})

    tex = _preamble(H) + r"""
% Subtle center divider
\draw[jcpRule, line width=0.55pt] (82.5, 2.5) -- (82.5, 61.5);

% ==================== PANEL (a) ====================
\node[paneltitle] at (2.2, 61.0) {(a) Mode-0-unweighted compressive calibration};

% Embedded clean Burgers profile frame
\begin{axis}[
  at={(4.2mm,30.2mm)}, anchor=south west, width=74.8mm, height=27.2mm,
  scale only axis=true,
  xmin=0, xmax=1, ymin=0, ymax=1,
  ticks=none,
  axis lines=box,
  axis line style={jcpRule, line width=0.55pt},
  axis background/.style={fill=white},
  clip=true,
]
  % Rarefaction & compressive regime bands
  \fill[jcpGreen, fill opacity=0.12] (axis cs:0.04,0) rectangle (axis cs:0.35,1);
  \fill[jcpVerm, fill opacity=0.14]  (axis cs:0.39,0) rectangle (axis cs:0.65,1);
  % Profile curve
  \addplot[jcpNavy, line width=1.15pt] table[x=x, y=u]{data/fig1_burgers_profile.dat};
  % Regime labels cleanly above the profile
  \node[font=\fontsize{6.0}{6.8}\selectfont, text=black, align=center, anchor=north]
    at (axis cs:0.195,0.955) {Rarefaction\\$\nabla\!\cdot\!\mathbf{F}'(\bar{u}) > 0$\\(damping)};
  \node[font=\fontsize{6.0}{6.8}\selectfont, text=black, align=center, anchor=north]
    at (axis cs:0.520,0.955) {Compressive\\$(-\nabla\!\cdot\!\mathbf{F}'(\bar{u}))_+$\\(energy pump)};
  \node[font=\fontsize{6.0}{6.8}\selectfont, text=black, align=center, anchor=center]
    at (axis cs:0.825,0.34) {Base flow $\hat{u}_{\mathbf{0}}$\\($\mathbb{T}_L^d$ or $\mathcal{D}$)};
\end{axis}
\node[lbls] at (34.5, 27.6) {Spatial coordinate $x$};

% Decoupled mode-0 and stochastic-mode stages (open pastel accents, hairline rules)
\draw[fill=jcpBlueBg, draw=jcpBlue, line width=0.72pt, rounded corners=1.2mm]
  (4.2, 4.0) rectangle (37.8, 20.6);
\node[font=\fontsize{6.6}{7.2}\selectfont\bfseries, text=black, anchor=north]
  at (21.0, 19.6) {Mean mode ($|\alpha|=0$)};
\node[font=\fontsize{6.0}{7.1}\selectfont, text=black, align=center, anchor=center]
  at (21.0, 10.6) {Unit weight ($w = 1$)\\Mass lift (per.\ Burgers)\\Preserves $e_{\mathrm{mean}}$};

\draw[fill=jcpVermBg, draw=jcpVerm, line width=0.72pt, rounded corners=1.2mm]
  (43.2, 4.0) rectangle (79.0, 20.6);
\node[font=\fontsize{6.6}{7.2}\selectfont\bfseries, text=black, anchor=north]
  at (61.1, 19.6) {Stochastic modes ($|\alpha|\ge 1$)};
\node[font=\fontsize{6.0}{7.1}\selectfont, text=black, align=center, anchor=center]
  at (61.1, 10.6) {Signed $w_{\mathrm{comp}}$ on front\\$\mathcal{L}_{\mathrm{eng}}$ overshoot guard\\Cuts radial bias $B_{\mathrm{norm}}$};

% Clean connectors
\draw[-{Stealth[length=2.1mm,width=1.4mm]}, jcpBlue, line width=0.80pt]
  (19.0, 30.2) -- (19.0, 20.9);
\draw[-{Stealth[length=2.1mm,width=1.4mm]}, jcpVerm, line width=0.85pt]
  (44.2, 30.2) to[out=-65, in=105] (56.5, 20.9);
\node[font=\fontsize{6.0}{6.5}\selectfont, text=black, anchor=west]
  at (55.8, 25.0) {$\mathrm{sg}\bigl(\nabla\!\cdot\!\mathbf{F}'(\hat{u}_{\mathbf{0}})\bigr)$};

% ==================== PANEL (b) ====================
\node[paneltitle] at (85.0, 61.0) {(b) Three-way hybrid DWR partition \& feedback};

% 4 disjoint index shells (origin at gx0=95.5, gy0=22.6)
\def\gx{95.5}
\def\gy{22.6}
\def\wact{40.5}
\def\wkt{24.2}
\def\hact{18.2}
\def\hp{14.8}

\fill[jcpNavy] (\gx, \gy) rectangle ({\gx+\wact}, {\gy+\hact});
\fill[jcpSky, fill opacity=0.38] ({\gx+\wact}, \gy) rectangle ({\gx+\wact+\wkt}, {\gy+\hact});
\fill[jcpAmber, fill opacity=0.34] (\gx, {\gy+\hact}) rectangle ({\gx+\wact}, {\gy+\hact+\hp});
\fill[black!10] ({\gx+\wact}, {\gy+\hact}) rectangle ({\gx+\wact+\wkt}, {\gy+\hact+\hp});

% Crisp white interior dividers
\draw[white, line width=1.1pt] ({\gx+\wact}, \gy) -- ({\gx+\wact}, {\gy+\hact+\hp});
\draw[white, line width=1.1pt] (\gx, {\gy+\hact}) -- ({\gx+\wact+\wkt}, {\gy+\hact});

% Coordinate axes
\draw[-{Stealth[length=2.1mm,width=1.4mm]}, black!88, line width=0.72pt]
  ({\gx-0.2}, {\gy-0.2}) -- ({\gx+\wact+\wkt+2.8}, {\gy-0.2});
\draw[-{Stealth[length=2.1mm,width=1.4mm]}, black!88, line width=0.72pt]
  ({\gx-0.2}, {\gy-0.2}) -- ({\gx-0.2}, {\gy+\hact+\hp+2.8});

% Axis labels and cut marks
\node[font=\fontsize{6.2}{6.6}\selectfont, text=black, anchor=north] at ({\gx+\wact}, {\gy-0.6}) {$K_t$};
\node[font=\fontsize{6.2}{6.6}\selectfont, text=black, anchor=east]  at ({\gx-0.8}, {\gy+\hact}) {$P$};
\node[font=\fontsize{6.4}{6.8}\selectfont, text=black, anchor=north] at ({\gx+0.5*(\wact+\wkt)}, {\gy-2.7})
  {Temporal chaos modes ($K_t \to K_t^{\mathrm{ref}}$)};
\node[font=\fontsize{6.4}{6.8}\selectfont, text=black, rotate=90, anchor=south] at ({\gx-4.4}, {\gy+0.5*(\hact+\hp)})
  {Chaos order ($P \to P^{\mathrm{ref}}$)};

% Shell labels
\node[font=\fontsize{6.0}{7.2}\selectfont\bfseries, text=white, align=center]
  at ({\gx+0.5*\wact}, {\gy+0.5*\hact})
  {$\mathcal{J}_{\mathrm{act}}$ ($\hat{u}_\alpha \neq 0$)\\Adjoint $z_{\mathrm{act}}$ + tangent $\tilde{e}_{\mathrm{NN}}$\\$\eta_{\mathrm{NN}}^{(2)} = \eta_{\mathrm{NN}}^{(1)} + Q(\tilde{e}_{\mathrm{NN}}) + \eta_{\mathrm{NN}}^{\mathrm{hess}}$};
\node[font=\fontsize{6.0}{7.0}\selectfont, text=black, align=center]
  at ({\gx+\wact+0.5*\wkt}, {\gy+0.5*\hact})
  {$\mathcal{J}_{\Delta K_t}$ ($\hat{u}_\alpha \equiv 0$)\\Tangent $\tilde{e}_{\Delta K_t}$\\$Q(\tilde{e}_{\Delta K_t}) + \eta_{K_t}^{\mathrm{fb}}$};
\node[font=\fontsize{6.0}{7.0}\selectfont, text=black, align=center]
  at ({\gx+0.5*\wact}, {\gy+\hact+0.5*\hp})
  {$\mathcal{J}_{\Delta P}$ ($\hat{u}_\alpha \equiv 0$)\\Tangent $\tilde{e}_{\Delta P}$,\; $Q(\tilde{e}_{\Delta P}) + \eta_P^{\mathrm{fb}}$};
\node[font=\fontsize{6.0}{6.8}\selectfont, text=black, align=center]
  at ({\gx+\wact+0.5*\wkt}, {\gy+\hact+0.5*\hp})
  {$\mathcal{J}_{\mathrm{corner}}$\\Cross-term\\shell $\eta_{\mathrm{corner}}^{\mathrm{net}}$};

% Back-reaction curved arrows + white-backed badge
\draw[-{Stealth[length=2.0mm,width=1.4mm]}, jcpVerm, line width=1.05pt]
  ({\gx+\wact+2.8}, {\gy+\hact-2.2}) to[out=145, in=35] ({\gx+\wact-3.5}, {\gy+\hact-2.2});
\draw[-{Stealth[length=2.0mm,width=1.4mm]}, jcpVerm, line width=1.05pt]
  ({\gx+3.6}, {\gy+\hact+2.6}) to[out=-135, in=135] ({\gx+3.6}, {\gy+\hact-3.0});
\node[fill=white, draw=jcpVerm, line width=0.55pt, rounded corners=0.6mm,
      inner sep=0.9pt, font=\fontsize{6.2}{6.6}\selectfont\bfseries, text=black]
  at ({\gx+\wact}, {\gy+\hact+2.5}) {$\eta_S^{\mathrm{fb}}$};

% Bottom Algorithm 1 decision strip
\draw[fill=jcpLight, draw=jcpNavy, line width=0.72pt, rounded corners=1.2mm]
  (86.2, 2.2) rectangle (162.8, 13.8);
\node[font=\fontsize{6.4}{6.9}\selectfont\bfseries, text=black, anchor=north]
  at (124.5, 13.2) {Algorithm 1: Anisotropic Refinement \& Regime Monitor};
\node[font=\fontsize{6.0}{6.8}\selectfont, text=black, anchor=center]
  at (124.5, 8.3) {Axis $= \arg\max\bigl\{|\eta_{\mathrm{NN}}^{(2)}|,\; |\eta_{K_t}^{\mathrm{net}}|,\; |\eta_P^{\mathrm{net}}|,\; |\eta_{\mathrm{corner}}^{\mathrm{net}}|\bigr\}$};
\node[font=\fontsize{6.0}{6.5}\selectfont, text=black, anchor=south]
  at (124.5, 3.0) {Regime flags:\; $\rho_{\mathrm{lin}}$,\; $\kappa_S$,\; $\langle D_{2,2}\rangle > \tau_{\mathrm{cl}}$};

% Arrow from partition to Algorithm 1
\draw[-{Stealth[length=2.0mm,width=1.4mm]}, jcpNavy, line width=0.80pt]
  (124.5, 16.5) -- (124.5, 14.0);
""" + _FOOTER
    (OUT_DIR / "fig1_method_schematic.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 2: Burgers ablation + unified Panel B (165.1 x 64.0 mm)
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
        "x_id": [v - 0.1152 for v in xa], "bn_id": bn_id,
        "x_od": [v + 0.1152 for v in xa], "bn_od": bn_od,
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

    # Exact rotated numeric labels centered on Panel (b) bars (w=6.2pt, g=0.5pt, W=67.4mm, span=7.1 -> ±0.1240)
    lbl_lines = []
    for i, (vi, ei, vo, eo) in enumerate(zip(evb_id, evb_id_s, evb_od, evb_od_s)):
        lbl_lines.append(
            rf"  \node[valtop] at (axis cs:{i-0.1240:.4f},{vi+ei+0.014:.4f}) {{{vi:.3f}}};"
        )
        lbl_lines.append(
            rf"  \node[valtop] at (axis cs:{i+0.1240:.4f},{vo+eo+0.014:.4f}) {{{vo:.3f}}};"
        )
    lbl_block = "\n".join(lbl_lines)

    tex = _preamble(H) + rf"""
% ==================== PANEL (a) ====================
\node[paneltitle] at (2.0, 61.2) {{(a) Five-scheme ablation (2000 ep, mode-0 weighted)}};
\node[keytxt] at (40.5, 56.6) {{%
  \tikz[baseline=-0.4ex]{{\fill[jcpBlue,draw=black!70,line width=0.25pt] (0,0) rectangle (2.6mm,1.8mm);}} $e_{{\mathrm{{var}}}}$ (Int)\hspace{{2.3mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpVerm,draw=black!70,line width=0.25pt] (0,0) rectangle (2.6mm,1.8mm);}} $e_{{\mathrm{{var}}}}$ (Bnd)\hspace{{2.3mm}}%
  \tikz[baseline=-0.3ex]{{\draw[jcpGreen,line width=0.9pt] (0,0) -- (3.0mm,0);\fill[jcpGreen] (1.5mm,0) circle[radius=0.55mm];}} $B_{{\mathrm{{norm}}}}$ (Int)\hspace{{2.3mm}}%
  \tikz[baseline=-0.3ex]{{\draw[jcpAmber,dashed,line width=0.9pt] (0,0) -- (3.0mm,0);\fill[jcpAmber] (1.5mm,0.0) ++(-0.48mm,-0.48mm) rectangle +(0.96mm,0.96mm);}} $B_{{\mathrm{{norm}}}}$ (Bnd)%
}};

\begin{{axis}}[
  jcpbar,
  at={{(10.5mm,10.5mm)}}, anchor=south west, width=56.0mm, height=42.5mm,
  enlarge x limits=false,
  ybar=0.8pt, bar width=6.4pt,
  xmin=-0.55, xmax=4.55,
  ymin=0.0, ymax=0.66,
  ytick={{0,0.1,0.2,0.3,0.4,0.5,0.6}},
  xtick={{0,1,2,3,4}},
  xticklabels={{Uniform,RAD,Uns.\\Grad,Signed\\Comp,Signed\\+ Eng}},
  xticklabel style={{font=\fontsize{{6.0}}{{6.6}}\selectfont, text=black, align=center}},
  ylabel={{Relative variance error $e_{{\mathrm{{var}}}}$}},
  error bars/error bar style={{black!85, line width=0.45pt}},
  error bars/error mark options={{rotate=90, mark size=1.4pt, line width=0.45pt}},
]
  \addplot[fill=jcpBlue, draw=black!70, line width=0.30pt,
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=ev_id, y error=ev_id_s]{{data/fig2a.dat}};
  \addplot[fill=jcpVerm, draw=black!70, line width=0.30pt,
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=ev_od, y error=ev_od_s]{{data/fig2a.dat}};
\end{{axis}}

% Secondary right axis for B_norm
\begin{{axis}}[
  scale only axis=true,
  at={{(10.5mm,10.5mm)}}, anchor=south west, width=56.0mm, height=42.5mm,
  axis x line=none,
  axis y line*=right,
  axis line style={{black!88, line width=0.50pt}},
  tick align=outside, major tick length=1.8pt,
  tick style={{black!88, line width=0.42pt}},
  tick label style={{font=\fontsize{{6.4}}{{7.0}}\selectfont, text=black}},
  xmin=-0.55, xmax=4.55,
  ymin=-0.26, ymax=0.06,
  ytick={{-0.25,-0.20,-0.15,-0.10,-0.05,0.00,0.05}},
  yticklabels={{$-0.25$,$-0.20$,$-0.15$,$-0.10$,$-0.05$,$0.00$,$0.05$}},
  ylabel={{Radial norm bias $B_{{\mathrm{{norm}}}}$}},
  ylabel style={{font=\fontsize{{7.2}}{{7.8}}\selectfont, text=black, yshift=-1.4pt}},
  ymajorgrids=false,
]
  \draw[jcpGray, densely dotted, line width=0.55pt] (axis cs:-0.55,0) -- (axis cs:4.55,0);
  \addplot[jcpGreen, line width=0.95pt, mark=*, mark size=1.45pt,
           mark options={{fill=jcpGreen, draw=white, line width=0.35pt}}]
    table[x=x_id, y=bn_id]{{data/fig2a.dat}};
  \addplot[jcpAmber, dashed, line width=0.95pt, mark=square*, mark size=1.35pt,
           mark options={{fill=jcpAmber, draw=white, line width=0.35pt}}]
    table[x=x_od, y=bn_od]{{data/fig2a.dat}};
\end{{axis}}

% ==================== PANEL (b) ====================
\node[paneltitle] at (85.0, 61.2) {{(b) Unified Panel B (2000 ep, mode-0 unweighted)}};
\node[keytxt] at (125.0, 56.6) {{%
  \tikz[baseline=-0.4ex]{{\fill[jcpBlue,draw=black!70,line width=0.25pt] (0,0) rectangle (2.6mm,1.8mm);}} Int ($\nu=0.04,\sigma=0.15$)\hspace{{4.0mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpVerm,draw=black!70,line width=0.25pt] (0,0) rectangle (2.6mm,1.8mm);}} Bnd ($\nu=0.02,\sigma=0.20$)%
}};

\begin{{axis}}[
  jcpbar,
  at={{(95.2mm,10.5mm)}}, anchor=south west, width=67.4mm, height=42.5mm,
  enlarge x limits=false,
  ybar=0.5pt, bar width=6.2pt,
  xmin=-0.55, xmax=6.55,
  ymin=0.0, ymax=0.70,
  ytick={{0,0.1,0.2,0.3,0.4,0.5,0.6,0.7}},
  xtick={{0,1,2,3,4,5,6}},
  xticklabels={{Unif.,RBA\\(vm.),RAD\\(res.),SA-\\PINN,Uns.\\Grad,Signed\\Comp,Signed\\+ Eng}},
  xticklabel style={{font=\fontsize{{5.9}}{{6.5}}\selectfont, text=black, align=center}},
  ylabel={{Relative variance error $e_{{\mathrm{{var}}}}$}},
  error bars/error bar style={{black!85, line width=0.42pt}},
  error bars/error mark options={{rotate=90, mark size=1.2pt, line width=0.42pt}},
]
  \addplot[fill=jcpBlue, draw=black!70, line width=0.28pt,
           error bars/.cd, y dir=both, y explicit]
    table[x=x, y=ev_id, y error=ev_id_s]{{data/fig2b.dat}};
  \addplot[fill=jcpVerm, draw=black!70, line width=0.28pt,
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

    ann_b = []
    for idx, v in enumerate(i1):
        if v < -0.3:
            ann_b.append(
                rf"  \node[font=\fontsize{{5.8}}{{6.1}}\selectfont\bfseries, text=black, anchor=north, fill=white, fill opacity=0.85, text opacity=1, inner sep=0.5pt] at (axis cs:{idx-0.1995:.4f},{v-0.12:.3f}) {{$-{abs(v):.2f}$}};"
            )
    for idx, v in enumerate(i2):
        halo = ", fill=white, fill opacity=0.82, text opacity=1" if abs(v - 1.0) < 0.2 else ""
        ann_b.append(
            rf"  \node[valtop{halo}] at (axis cs:{idx:.3f},{v+0.14:.3f}) {{{v:.2f}}};"
        )
    ann_b_block = "\n".join(ann_b)

    tex = _preamble(H) + rf"""
% ==================== PANEL (a) ====================
\node[paneltitle] at (2.0, 61.2) {{(a) Shell back-reaction correction ($I_{{\mathrm{{dir}}}}$ vs.\ $I_{{\mathrm{{fb}}}}$)}};
\node[keytxt] at (41.0, 56.6) {{%
  \tikz[baseline=-0.4ex]{{\fill[jcpAmber,draw=black!70,line width=0.25pt] (0,0) rectangle (2.6mm,1.8mm);}} Direct $I_{{\mathrm{{dir}}}}$\hspace{{2.8mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpBlue,draw=black!70,line width=0.25pt] (0,0) rectangle (2.6mm,1.8mm);}} Net $I_{{\mathrm{{fb}}}}$\hspace{{2.8mm}}%
  \tikz[baseline=-0.3ex]{{\draw[jcpGray,dashed,line width=0.75pt] (0,0) -- (3.2mm,0);}} Exact ($I=1$)%
}};

\begin{{axis}}[
  jcpbar,
  at={{(10.5mm,13.5mm)}}, anchor=south west, width=67.5mm, height=39.5mm,
  enlarge x limits=false,
  ybar=0.5pt, bar width=5.6pt,
  xmin=-0.55, xmax=7.55,
  ymin=-2.00, ymax=3.30,
  ytick={{-2,-1,0,1,2,3}},
  xtick={{0,1,2,3,4,5,6,7}},
  xticklabels={{{{(3,2)\\$Q_{{\mathrm{{st}}}}$}},{{(5,1)\\$Q_{{\mathrm{{st}}}}$}},{{(5,1)\\$Q_T$}},{{(5,2)\\$Q_{{\mathrm{{loc}}}}$}},{{(3,2)\\$Q_{{\mathrm{{st}}}}$}},{{(3,2)\\$Q_T$}},{{(5,2)\\$Q_T$}},{{(5,2)\\$Q_{{\mathrm{{loc}}}}$}}}},
  xticklabel style={{font=\fontsize{{5.8}}{{6.4}}\selectfont, text=black, align=center}},
  ylabel={{DWR effectivity index}},
]
  \draw[jcpGray, densely dotted, line width=0.55pt] (axis cs:-0.55,0) -- (axis cs:7.55,0);
  \draw[jcpGray, dashed, line width=0.75pt] (axis cs:-0.55,1) -- (axis cs:7.55,1);
  \draw[black!40, dashed, line width=0.60pt] (axis cs:3.5,-2.0) -- (axis cs:3.5,3.3);
  \addplot[fill=jcpAmber, draw=black!70, line width=0.28pt] table[x=x, y=i_dir]{{data/fig3a.dat}};
  \addplot[fill=jcpBlue,  draw=black!70, line width=0.28pt] table[x=x, y=i_fb]{{data/fig3a.dat}};
\end{{axis}}
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (27.4, 4.0) {{Burgers}};
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (61.2, 4.0) {{Allen--Cahn}};

% ==================== PANEL (b) ====================
\node[paneltitle] at (85.0, 61.2) {{(b) 3-seed Burgers Panel B DWR (2000 ep, Table 6B)}};
\node[keytxt] at (125.0, 56.6) {{%
  \tikz[baseline=-0.4ex]{{\fill[jcpSky,draw=black!70,line width=0.25pt] (0,0) rectangle (2.5mm,1.8mm);}} $I_{{\mathrm{{NN}}}}^{{(1)}}$ (lin.)\hspace{{2.4mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpVerm,draw=black!70,line width=0.25pt] (0,0) rectangle (2.5mm,1.8mm);}} $I_{{\mathrm{{NN}}}}^{{(2)}}$ (quad.)\hspace{{2.4mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpGreen,draw=black!70,line width=0.25pt] (0,0) rectangle (2.5mm,1.8mm);}} $I_{{K_t}}$ (shell)\hspace{{2.4mm}}%
  \tikz[baseline=-0.3ex]{{\draw[jcpGray,dashed,line width=0.75pt] (0,0) -- (3.0mm,0);}} $I=1$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(94.2mm,13.5mm)}}, anchor=south west, width=68.5mm, height=39.5mm,
  enlarge x limits=false,
  ybar=0.4pt, bar width=4.4pt,
  xmin=-0.55, xmax=7.55,
  ymin=-5.45, ymax=2.85,
  ytick={{-5,-4,-3,-2,-1,0,1,2}},
  xtick={{0,1,2,3,4,5,6,7}},
  xticklabels={{Int U\\$Q_{{\mathrm{{st}}}}$,Int SE\\$Q_{{\mathrm{{st}}}}$,Int SE\\$Q_T$,Int SE\\$Q_{{\mathrm{{loc}}}}$,Bnd U\\$Q_{{\mathrm{{st}}}}$,Bnd SE\\$Q_{{\mathrm{{st}}}}$,Bnd SE\\$Q_T$,Bnd SE\\$Q_{{\mathrm{{loc}}}}$}},
  xticklabel style={{font=\fontsize{{5.8}}{{6.4}}\selectfont, text=black, align=center}},
  ylabel={{3-seed DWR effectivity index}},
]
  \draw[jcpGray, densely dotted, line width=0.55pt] (axis cs:-0.55,0) -- (axis cs:7.55,0);
  \draw[jcpGray, dashed, line width=0.75pt] (axis cs:-0.55,1) -- (axis cs:7.55,1);
  \draw[black!40, dashed, line width=0.60pt] (axis cs:3.5,-5.45) -- (axis cs:3.5,2.85);
  \addplot[fill=jcpSky,   draw=black!70, line width=0.26pt] table[x=x, y=i1]{{data/fig3b.dat}};
  \addplot[fill=jcpVerm,  draw=black!70, line width=0.26pt] table[x=x, y=i2]{{data/fig3b.dat}};
  \addplot[fill=jcpGreen, draw=black!70, line width=0.26pt] table[x=x, y=ikt]{{data/fig3b.dat}};
{ann_b_block}
\end{{axis}}
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (111.3, 4.0) {{Interior (Int)}};
\node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black] at (145.6, 4.0) {{Boundary (Bnd)}};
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
         ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["std"], "jcpBlue"),
        (ac16["Int_eps0.08_sig0.15"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac16["Int_eps0.08_sig0.15"]["Q_st"]["summary"]["I_Kt"]["std"], "jcpBlue"),
        (ac13["Int_eps0.08_sig0.15"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac13["Int_eps0.08_sig0.15"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["std"], "jcpBlue"),
        (ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_Kt"]["std"], "jcpSky"),
        (ac16["Bnd_eps0.04_sig0.25"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac16["Bnd_eps0.04_sig0.25"]["Q_st"]["summary"]["I_Kt"]["std"], "jcpSky"),
        (ac13["Bnd_eps0.04_sig0.25"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["mean"],
         ac13["Bnd_eps0.04_sig0.25"]["Kt5_P2"]["Q_st"]["summary"]["I_Kt"]["std"], "jcpSky"),
        (ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["mean"],
         ac13["Int_eps0.08_sig0.15"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["std"], "jcpGreen"),
        (ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["mean"],
         ac13["Bnd_eps0.04_sig0.25"]["Kt5_P1"]["Q_st"]["summary"]["I_P"]["std"], "jcpVerm"),
    ]

    bar_plots = []
    for idx, (v, e, col) in enumerate(bars):
        bar_plots.append(
            rf"  \addplot[fill={col}, draw=black!75, line width=0.35pt, error bars/.cd, y dir=both, y explicit] coordinates {{({idx},{v:.6f}) +- (0,{e:.6f})}};"
        )
        bar_plots.append(
            rf"  \node[font=\fontsize{{5.9}}{{6.2}}\selectfont\bfseries, text=black, anchor=south, fill=white, fill opacity=0.85, text opacity=1, inner sep=0.5pt] at (axis cs:{idx},{v+e+0.024:.4f}) {{{v:.3f}}};"
        )
    bar_block = "\n".join(bar_plots)

    tex = _preamble(H) + rf"""
% ==================== PANEL (a) ====================
\node[paneltitle] at (2.0, 60.2) {{(a) Work-precision Pareto frontier on Allen--Cahn}};
\node[keytxt] at (42.2, 55.6) {{%
  \tikz[baseline=-0.4ex]{{\fill[jcpGreen,draw=black,line width=0.35pt] (0,0) circle[radius=0.85mm];}} $(5,1)$\hspace{{2.2mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpVerm,draw=black,line width=0.35pt] (-0.75mm,-0.75mm) rectangle (0.75mm,0.75mm);}} $(3,2)$\hspace{{2.2mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpBlue,draw=black,line width=0.35pt] (0,0.85mm)--(-0.85mm,-0.65mm)--(0.85mm,-0.65mm)--cycle;}} $(5,2)$\hspace{{2.8mm}}%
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
  xlabel={{Mean GPU training time (s)}},
  ylabel={{Relative error in $Q_{{\mathrm{{st}}}}$}},
]
  % Pareto reference segment (Int (5,1) -> Int (5,2))
  \draw[jcpGray, dashed, line width=0.75pt] (axis cs:{t51-3.5:.2f},{i51:.5f}) -- (axis cs:{t52-3.5:.2f},{i52:.5f});
  % Vertical dotted connectors per config
  \draw[jcpGreen, densely dotted, line width=0.80pt] (axis cs:{t51-3.5:.2f},{i51:.5f}) -- (axis cs:{t51+3.5:.2f},{b51:.5f});
  \draw[jcpVerm,  densely dotted, line width=0.80pt] (axis cs:{t32-3.5:.2f},{i32:.5f}) -- (axis cs:{t32+3.5:.2f},{b32:.5f});
  \draw[jcpBlue,  densely dotted, line width=0.80pt] (axis cs:{t52-3.5:.2f},{i52:.5f}) -- (axis cs:{t52+3.5:.2f},{b52:.5f});

  % Markers: Int (filled), Bnd (white-filled thick edge)
  \addplot[only marks, mark=*, mark size=2.3pt, mark options={{fill=jcpGreen, draw=black, line width=0.45pt}}]
    coordinates {{({t51-3.5:.2f},{i51:.5f})}};
  \addplot[only marks, mark=*, mark size=2.3pt, mark options={{fill=white, draw=jcpGreen, line width=1.05pt}}]
    coordinates {{({t51+3.5:.2f},{b51:.5f})}};

  \addplot[only marks, mark=square*, mark size=2.2pt, mark options={{fill=jcpVerm, draw=black, line width=0.45pt}}]
    coordinates {{({t32-3.5:.2f},{i32:.5f})}};
  \addplot[only marks, mark=square*, mark size=2.2pt, mark options={{fill=white, draw=jcpVerm, line width=1.05pt}}]
    coordinates {{({t32+3.5:.2f},{b32:.5f})}};

  \addplot[only marks, mark=triangle*, mark size=2.7pt, mark options={{fill=jcpBlue, draw=black, line width=0.45pt}}]
    coordinates {{({t52-3.5:.2f},{i52:.5f})}};
  \addplot[only marks, mark=triangle*, mark size=2.7pt, mark options={{fill=white, draw=jcpBlue, line width=1.05pt}}]
    coordinates {{({t52+3.5:.2f},{b52:.5f})}};

  % Clean direct label for (3,2)
  \node[font=\fontsize{{5.9}}{{6.4}}\selectfont, text=black, anchor=west]
    at (axis cs:107,0.129) {{$(3,2)$: $J=55$}};
  % Clean callout for anisotropic (5,1)
  \draw[-{{Stealth[length=1.9mm,width=1.2mm]}}, jcpGreen, line width=0.80pt]
    (axis cs:118,0.064) -- (axis cs:{t51+6.5:.2f},{b51+0.004:.5f});
  \node[fill=jcpGreenBg, draw=jcpGreen, line width=0.55pt, rounded corners=0.8mm,
        inner sep=1.8pt, font=\fontsize{{6.0}}{{6.9}}\selectfont, text=black, align=left, anchor=west]
    at (axis cs:118,0.066) {{Anisotropic $(5,1)$ ($J=16$):\\{speed_ratio:.1f}$\times$ faster, lower $Q_{{\mathrm{{st}}}}$\\error than $(5,2)$ ($J=136$)}};
\end{{axis}}

% ==================== PANEL (b) ====================
\node[paneltitle] at (85.0, 60.2) {{(b) 3-seed $N_x=N_t=64$ $I_{{K_t}}$ \& $P=1$ $I_P$ effectivity}};
\node[keytxt] at (126.5, 55.6) {{%
  \tikz[baseline=-0.4ex]{{\fill[jcpBlue,draw=black!75,line width=0.25pt] (0,0) rectangle (2.4mm,1.8mm);}} Int $I_{{K_t}}$\hspace{{2.1mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpSky,draw=black!75,line width=0.25pt] (0,0) rectangle (2.4mm,1.8mm);}} Bnd $I_{{K_t}}$\hspace{{2.1mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpGreen,draw=black!75,line width=0.25pt] (0,0) rectangle (2.4mm,1.8mm);}} Int $I_P$\hspace{{2.1mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpVerm,draw=black!75,line width=0.25pt] (0,0) rectangle (2.4mm,1.8mm);}} Bnd $I_P$\hspace{{2.1mm}}%
  \tikz[baseline=-0.3ex]{{\draw[jcpGray,dashed,line width=0.75pt] (0,0) -- (3.0mm,0);}} $I=1$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(94.2mm,12.2mm)}}, anchor=south west, width=68.5mm, height=40.0mm,
  enlarge x limits=false,
  ybar=0pt, bar width=13.5pt,
  bar shift=0pt,
  xmin=-0.65, xmax=7.65,
  ymin=0.0, ymax=1.28,
  ytick={{0,0.2,0.4,0.6,0.8,1.0,1.2}},
  xtick={{0,1,2,3,4,5,6,7}},
  xticklabels={{{{Int\\(5,1)\\$I_{{K_t}}$}},{{Int\\(3,2)\\$I_{{K_t}}$}},{{Int\\(5,2)\\$I_{{K_t}}$}},{{Bnd\\(5,1)\\$I_{{K_t}}$}},{{Bnd\\(3,2)\\$I_{{K_t}}$}},{{Bnd\\(5,2)\\$I_{{K_t}}$}},{{Int\\(5,1)\\$I_P$}},{{Bnd\\(5,1)\\$I_P$}}}},
  xticklabel style={{font=\fontsize{{5.9}}{{6.5}}\selectfont, text=black, align=center}},
  ylabel={{3-seed DWR effectivity on $Q_{{\mathrm{{st}}}}$}},
  error bars/error bar style={{black!85, line width=0.45pt}},
  error bars/error mark options={{rotate=90, mark size=1.4pt, line width=0.45pt}},
]
  \draw[jcpGray, dashed, line width=0.78pt] (axis cs:-0.65,1.0) -- (axis cs:7.65,1.0);
  \draw[black!35, dashed, line width=0.55pt] (axis cs:5.5,0.0) -- (axis cs:5.5,1.28);
{bar_block}
\end{{axis}}
""" + _FOOTER
    (OUT_DIR / "fig4_allencahn_work_precision.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 5: OUU suboptimality & wall-clock break-even (165.1 x 63.0 mm)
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

    lbl_a = []
    for i, (v1, v2, v3) in enumerate(zip(m_p1, m_p2, m_sup)):
        lbl_a.append(rf"  \node[font=\fontsize{{6.0}}{{6.3}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:{i-0.188:.4f},{v1+0.06:.3f}) {{{v1:.2f}}};")
        lbl_a.append(rf"  \node[font=\fontsize{{6.0}}{{6.3}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:{i:.4f},{v2+0.06:.3f}) {{{v2:.2f}}};")
        lbl_a.append(rf"  \node[font=\fontsize{{6.0}}{{6.3}}\selectfont, text=black, anchor=south, inner sep=0.6pt] at (axis cs:{i+0.188:.4f},{v3+0.06:.3f}) {{{v3:.2f}}};")
    lbl_a_block = "\n".join(lbl_a)

    d3 = s23["part_d3"]
    sup_off = float(d3["methods"]["supervised_fair_N256"]["summary"]["offline_s"]["mean"])
    sup_on = float(d3["methods"]["supervised_fair_N256"]["summary"]["online_s"]["mean"])
    p2_off = float(d3["methods"]["pi_wce_p2"]["summary"]["offline_s"]["mean"])
    p2_on = float(d3["methods"]["pi_wce_p2"]["summary"]["online_s"]["mean"])
    adj_tot = float(d3["adj_total_s"])
    ad_tot = float(d3["ad_total_est_s"])

    be_adj = float(d3["methods"]["pi_wce_p2"]["summary"]["be_adj"]["mean"])
    alg1_be_adj = float(d3["full_alg1_be_adj"]["mean"])
    spd_adj = float(d3["methods"]["pi_wce_p2"]["summary"]["speedup_adj"]["mean"])
    mc_s = float(d3["methods"]["pi_wce_p2"]["summary"]["mc_full_risk_surr_err"]["mean"]) * 100.0

    totals = [sup_off + sup_on, p2_off + p2_on, adj_tot, ad_tot]
    lbl_b = "\n".join(
        rf"  \node[font=\fontsize{{6.4}}{{6.8}}\selectfont\bfseries, text=black, anchor=south, inner sep=0.8pt] at (axis cs:{i},{t+8.0:.1f}) {{{t:.0f} s}};"
        for i, t in enumerate(totals)
    )

    tex = _preamble(H) + rf"""
% ==================== PANEL (a) ====================
\node[paneltitle] at (2.0, 60.2) {{(a) 3-seed OUU suboptimality (S23, 0-label vs.\ Sobol)}};
\node[keytxt] at (42.5, 55.6) {{%
  \tikz[baseline=-0.4ex]{{\fill[jcpAmber,draw=black!75,line width=0.25pt] (0,0) rectangle (2.3mm,1.8mm);}} PI-WCE $(5,1)$\hspace{{2.1mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpBlue,draw=black!75,line width=0.25pt] (0,0) rectangle (2.3mm,1.8mm);}} PI-WCE $(5,2)$\hspace{{2.1mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpGreen,draw=black!75,line width=0.25pt] (0,0) rectangle (2.3mm,1.8mm);}} Fair Sup.\ $N=256$%
}};

\begin{{axis}}[
  jcpbar,
  at={{(11.0mm,11.2mm)}}, anchor=south west, width=66.5mm, height=40.8mm,
  enlarge x limits=false,
  ybar=1.2pt, bar width=10.5pt,
  xmin=-0.52, xmax=2.52,
  ymin=0.0, ymax=4.55,
  ytick={{0,1,2,3,4}},
  xtick={{0,1,2}},
  xticklabels={{$d_a=3$\\(60 q),$d_a=6$\\(20 q),Joint 8D\\(24 q)}},
  xticklabel style={{font=\fontsize{{6.4}}{{7.0}}\selectfont, text=black, align=center}},
  ylabel={{Mean suboptimality gap ($\times 10^{{-3}}$)}},
]
  \addplot[fill=jcpAmber, draw=black!75, line width=0.30pt] table[x=x, y=p1]{{data/fig5a.dat}};
  \addplot[fill=jcpBlue,  draw=black!75, line width=0.30pt] table[x=x, y=p2]{{data/fig5a.dat}};
  \addplot[fill=jcpGreen, draw=black!75, line width=0.30pt] table[x=x, y=sup]{{data/fig5a.dat}};
{lbl_a_block}
\end{{axis}}

% ==================== PANEL (b) ====================
\node[paneltitle] at (85.0, 60.2) {{(b) End-to-end 60-query $d_a=3$ wall clock (T4 GPU)}};
\node[keytxt] at (126.5, 55.6) {{%
  \tikz[baseline=-0.4ex]{{\fill[black!18,draw=black!75,line width=0.25pt] (0,0) rectangle (2.6mm,1.8mm);}} Offline data/train\hspace{{3.8mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpBlue,draw=black!75,line width=0.25pt] (0,0) rectangle (2.6mm,1.8mm);}} Online 60-query solve%
}};

\begin{{axis}}[
  jcpbar,
  at={{(94.8mm,11.2mm)}}, anchor=south west, width=67.8mm, height=40.8mm,
  enlarge x limits=false,
  ybar stacked,
  bar width=16.5pt,
  xmin=-0.58, xmax=3.58,
  ymin=0.0, ymax=470.0,
  ytick={{0,100,200,300,400}},
  xtick={{0,1,2,3}},
  xticklabels={{{{Fair Sup.\\$N=256$}},{{PI-WCE\\$(5,2)$}},{{Adj-WCE\\(hand-coded)}},{{AD-WCE\\(unrolled est.)}}}},
  xticklabel style={{font=\fontsize{{5.9}}{{6.5}}\selectfont, text=black, align=center}},
  ylabel={{Total 60-query wall-clock time (s)}},
]
  % Offline segment
  \addplot[fill=black!18, draw=black!75, line width=0.35pt] coordinates {{
    (0,{sup_off:.3f}) (1,{p2_off:.3f}) (2,0) (3,0)
  }};
  % Online segment (color-matched per method)
  \addplot[fill=jcpGreen, draw=black!75, line width=0.35pt] coordinates {{(0,{sup_on:.3f}) (1,0) (2,0) (3,0)}};
  \addplot[fill=jcpBlue,  draw=black!75, line width=0.35pt] coordinates {{(0,0) (1,{p2_on:.3f}) (2,0) (3,0)}};
  \addplot[fill=jcpVerm,  draw=black!75, line width=0.35pt] coordinates {{(0,0) (1,0) (2,{adj_tot:.3f}) (3,0)}};
  \addplot[fill=jcpAmber, draw=black!75, line width=0.35pt] coordinates {{(0,0) (1,0) (2,0) (3,{ad_tot:.3f})}};
{lbl_b}

  % Summary callout cleanly in open upper-left
  \node[fill=jcpLight, draw=jcpRule, line width=0.55pt, rounded corners=0.8mm,
        inner sep=2.0pt, font=\fontsize{{5.9}}{{6.9}}\selectfont, text=black, align=left, anchor=north west]
    at (axis cs:-0.48,448) {{PI-WCE BE vs.\ Adj: {be_adj:.1f}\,q (Alg.\,1: {alg1_be_adj:.1f})\\Online: {spd_adj:.1f}$\times$ vs.\ Adj-WCE\\Full-risk vs.\ 4k-MC: {mc_s:.2f}\%}};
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

    offsets = [-0.2225, -0.0742, 0.0742, 0.2225]
    series = ["unif", "fixed", "surr", "icpe"]
    lbl_b = []
    for i in range(4):
        for off, key in zip(offsets, series):
            v = cols[key][i]
            lbl_b.append(rf"  \node[valtop] at (axis cs:{i+off:.3f},{v+0.008:.4f}) {{{f'{v:.2f}'.lstrip('0')}}};")
    lbl_b_block = "\n".join(lbl_b)

    tex = _preamble(H) + rf"""
% ==================== PANEL (a) ====================
\node[paneltitle] at (2.0, 55.4) {{(a) Compressive P\'eclet gate (1D Burgers, $T = 2.0$)}};
\node[keytxt, align=center] at (42.5, 49.6) {{%
  \tikz[baseline=-0.3ex]{{\draw[jcpVerm,line width=1.05pt] (0,0)--(3.0mm,0);}} Bnd ($\nu=0.02$): IC-anch.\hspace{{2.6mm}}%
  \tikz[baseline=-0.3ex]{{\draw[jcpAmber,dashed,line width=0.95pt] (0,0)--(3.0mm,0);}} Bnd: surr.-meas.\\[0.5mm]%
  \tikz[baseline=-0.3ex]{{\draw[jcpBlue,line width=1.05pt] (0,0)--(3.0mm,0);}} Int ($\nu=0.05$): IC-anch.\hspace{{3.1mm}}%
  \tikz[baseline=-0.3ex]{{\draw[jcpSky,dashed,line width=0.95pt] (0,0)--(3.0mm,0);}} Int: surr.-meas.%
}};

\begin{{axis}}[
  jcpopen,
  at={{(11.4mm,9.6mm)}}, anchor=south west, width=65.2mm, height=35.5mm,
  enlarge x limits=false,
  xmin=0.0, xmax=2.0,
  ymin=-0.02, ymax=1.04,
  xtick={{0.0,0.5,1.0,1.5,2.0}},
  ytick={{0.0,0.2,0.4,0.6,0.8,1.0}},
  xlabel={{Physical time $t$}},
  ylabel={{Gate factor $c_{{\mathrm{{eff}}}}(t)\,/\,c$}},
]
  \addplot[fill=jcpAmber, fill opacity=0.16, draw=none] table[x=x, y=y]{{data/fig6a_band.dat}} -- cycle;
  \addplot[jcpVerm,  line width=1.10pt] table[x=t, y=bnd_ic]{{data/fig6a.dat}};
  \addplot[jcpAmber, dashed, line width=0.95pt] table[x=t, y=bnd_sr]{{data/fig6a.dat}};
  \addplot[jcpBlue,  line width=1.10pt] table[x=t, y=int_ic]{{data/fig6a.dat}};
  \addplot[jcpSky,   dashed, line width=0.95pt] table[x=t, y=int_sr]{{data/fig6a.dat}};

  \draw[-{{Stealth[length=1.9mm,width=1.2mm]}}, black!80, line width=0.70pt]
    (axis cs:0.99,0.29) -- (axis cs:0.75,0.45);
  \node[font=\fontsize{{6.0}}{{6.6}}\selectfont, text=black, align=left, anchor=west]
    at (axis cs:1.01,0.27) {{Front-smoothing\\shutoff}};
\end{{axis}}

% ==================== PANEL (b) ====================
\node[paneltitle] at (85.0, 55.4) {{(b) Diffusive interior calibration (matched WCE)}};
\node[keytxt, align=center] at (126.5, 49.6) {{%
  \tikz[baseline=-0.4ex]{{\fill[jcpGray,draw=white,line width=0.2pt] (0,0) rectangle (2.4mm,1.8mm);}} Uniform\hspace{{4.2mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpVerm,draw=white,line width=0.2pt] (0,0) rectangle (2.4mm,1.8mm);}} Fixed-$c$ Signed+Eng\\[0.5mm]%
  \tikz[baseline=-0.4ex]{{\fill[jcpSky,draw=white,line width=0.2pt] (0,0) rectangle (2.4mm,1.8mm);}} Surr-Gated+Eng\hspace{{2.3mm}}%
  \tikz[baseline=-0.4ex]{{\fill[jcpGreen,draw=white,line width=0.2pt] (0,0) rectangle (2.4mm,1.8mm);}} IC-Pe-Gated+Eng%
}};

\begin{{axis}}[
  jcpbar,
  at={{(94.6mm,9.6mm)}}, anchor=south west, width=68.0mm, height=35.5mm,
  enlarge x limits=false,
  ybar=0.5pt, bar width=6.6pt,
  xmin=-0.52, xmax=3.52,
  ymin=0.0, ymax=0.365,
  ytick={{0.0,0.1,0.2,0.3}},
  xtick={{0,1,2,3}},
  xticklabels={{1D Int\\$e_{{\mathrm{{var}}}}$,1D Int\\$\mathrm{{Err}}(Q_T)$,2D Int\\$e_{{\mathrm{{var}}}}$,2D Int\\$\mathrm{{Err}}(Q_{{\mathrm{{st}}}})$}},
  xticklabel style={{font=\fontsize{{6.0}}{{6.6}}\selectfont, text=black, align=center}},
  ylabel={{Relative error (3-seed mean)}},
]
  \addplot[fill=jcpGray,  draw=white, line width=0.25pt] table[x=x, y=unif]{{data/fig6b.dat}};
  \addplot[fill=jcpVerm,  draw=white, line width=0.25pt] table[x=x, y=fixed]{{data/fig6b.dat}};
  \addplot[fill=jcpSky,   draw=white, line width=0.25pt] table[x=x, y=surr]{{data/fig6b.dat}};
  \addplot[fill=jcpGreen, draw=white, line width=0.25pt] table[x=x, y=icpe]{{data/fig6b.dat}};
{lbl_b_block}
\end{{axis}}
""" + _FOOTER
    (OUT_DIR / "fig6_activity_gate_t2.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 7: Hybrid PGFPlots 2x4 physical fields (165.1 x 79.0 mm)
# ---------------------------------------------------------------------------
def _save_borderless_field(path: Path, arr: np.ndarray, cmap: str, vmin: float, vmax: float, contours: tuple | None = None) -> None:
    fig = plt.figure(figsize=(2.0, 2.0), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(arr.T, origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    if contours is not None:
        bxx, byy, comp_div, levels = contours
        ax.contour(bxx, byy, comp_div, levels=levels, colors="white", linewidths=0.95, alpha=0.94)
    ax.set_axis_off()
    fig.savefig(path, dpi=300, format="png", pad_inches=0.0)
    plt.close(fig)


def _save_borderless_cbar(path: Path, cmap: str, vmin: float, vmax: float) -> None:
    grad = np.linspace(vmin, vmax, 256).reshape(-1, 1)
    fig = plt.figure(figsize=(0.18, 2.0), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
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
        ("a", u_bar,    "viridis",  float(u_bar.min()),  float(u_bar.max()),  contours,
         r"(a) 2D Burgers $\bar{u} + (-\nabla\!\cdot\!F')_+$", [0.90, 0.98, 1.06, 1.14], ["0.90","0.98","1.06","1.14"], ""),
        ("b", v_ref,    "magma",    float(v_ref.min()),  float(v_ref.max()),  None,
         r"(b) Reference $\mathrm{Var}_{\mathrm{ref}}$", [0.04, 0.08, 0.12, 0.15], ["0.04","0.08","0.12","0.15"], ""),
        ("c", err_uni,  "RdBu_r",   -vmax_b,             vmax_b,              None,
         r"(c) $\mathrm{Var}_{\mathrm{Unif}}-\mathrm{Var}_{\mathrm{ref}}$", [-0.08, -0.04, 0.0, 0.04, 0.08], ["$-0.08$","$-0.04$","0.00","0.04","0.08"], ""),
        ("d", err_icpe, "RdBu_r",   -vmax_b,             vmax_b,              None,
         r"(d) $\mathrm{Var}_{\mathrm{IC\text{-}Pe+Eng}}-\mathrm{Var}_{\mathrm{ref}}$", [-0.08, -0.04, 0.0, 0.04, 0.08], ["$-0.08$","$-0.04$","0.00","0.04","0.08"], ""),
        ("e", u0_ac,    "coolwarm", float(u0_ac.min()),  float(u0_ac.max()),  None,
         r"(e) 2D Allen--Cahn $u_{\mathbf{0}}(x,y,T)$", [-0.6, -0.3, 0.0, 0.25], ["$-0.6$","$-0.3$","0.0","0.25"], ""),
        ("f", d22_xy,   "inferno",  0.0,                 d22_max,             None,
         r"(f) Closure defect $D_{2,2}(x,y,T)$", [0.0, 2e-3, 4e-3, 6e-3], ["0","2","4","6"], r"$\times 10^{-3}$"),
        ("g", ac_e22,   "viridis",  0.0,                 vmax_a,              None,
         r"(g) $|\mathrm{Var}(\mathcal{C}_{2,2})-\mathrm{Var}(\mathcal{C}_{2,4})|$", [0.0, 1e-3, 2e-3, 3e-3, 4e-3], ["0","1","2","3","4"], r"$\times 10^{-3}$"),
        ("h", ac_e23,   "viridis",  0.0,                 vmax_a,              None,
         r"(h) $|\mathrm{Var}(\mathcal{C}_{2,3})-\mathrm{Var}(\mathcal{C}_{2,4})|$", [0.0, 1e-3, 2e-3, 3e-3, 4e-3], ["0","1","2","3","4"], r"$\times 10^{-3}$"),
    ]

    blocks = []
    pw = 27.6   # panel width & height (mm)
    cw = 2.0    # colorbar width (mm)
    x0 = 8.4
    dx = 39.6   # column pitch (mm) -> 8.4 + 3*39.6 + 27.6 + 1.0 + 2.0 + 6.9 = 164.7 mm <= 165.1 mm
    y_rows = [44.2, 8.2]

    for idx, (tag, arr, cmap, vmin, vmax, cont, title, yticks, ytlabs, exp_lbl) in enumerate(panels):
        r = idx // 4
        c = idx % 4
        px = x0 + c * dx
        py = y_rows[r]

        _save_borderless_field(DATA_DIR / f"fig7_panel_{tag}.png", arr, cmap, vmin, vmax, cont)
        _save_borderless_cbar(DATA_DIR / f"fig7_cb_{tag}.png", cmap, vmin, vmax)

        ytl_opt = "yticklabels={0,0.5,1}" if c == 0 else "yticklabels=\\empty"
        ylabel_opt = "ylabel={$y$}," if c == 0 else ""
        xlabel_opt = "xlabel={$x$}," if r == 1 else ""
        xtl_opt = "xticklabels={0,0.5,1}" if r == 1 else "xticklabels=\\empty"
        tick_str = ",".join(f"{t:.6g}" for t in yticks)
        tlab_str = ",".join(ytlabs)
        exp_node = (
            rf"\node[font=\fontsize{{5.5}}{{5.9}}\selectfont, text=black, anchor=south west, inner sep=0pt] at ({px+pw+0.6:.2f}, {py+pw+0.75:.2f}) {{{exp_lbl}}};"
            if exp_lbl else ""
        )
        t_x = px + (0.43 * pw if exp_lbl else 0.5 * pw)

        xy_opts = ""
        if xlabel_opt and ylabel_opt:
            xy_opts = f"\n  {xlabel_opt} {ylabel_opt}"
        elif xlabel_opt:
            xy_opts = f"\n  {xlabel_opt}"
        elif ylabel_opt:
            xy_opts = f"\n  {ylabel_opt}"

        blocks.append(rf"""
% Panel ({tag})
\node[font=\fontsize{{6.3}}{{6.7}}\selectfont, text=black, anchor=south]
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
\end{{axis}}
\begin{{axis}}[
  scale only axis=true,
  at={{({px+pw+1.0:.2f}mm,{py:.2f}mm)}}, anchor=south west, width={cw:.2f}mm, height={pw:.2f}mm,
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
{exp_node}""")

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
