# Energy-Calibrated and Goal-Oriented Adaptive Wiener Chaos Operators for Nonlinear Stochastic Partial Differential Equations

Reference implementation, reproducible diagnostics, multi-seed GPU benchmarks, and manuscript sources for *Energy-Calibrated and Goal-Oriented Adaptive Wiener Chaos Operators for Nonlinear Stochastic Partial Differential Equations*.

## Methodological Highlights

1. **Dynamics-Aligned & Mass-Conserving Separable DeepONet (`src/models/transport_aligned_deeponet.py`, `src/models/burgers_2d_wce.py`, `src/diagnostics/tangent_amplification.py`):**
   - Evaluates periodic trunk features with trigonometric initial-condition lifting and enforces exact zeroth-order spatial mass conservation strictly for conservative 1D and 2D Burgers transport (disabled for non-conservative Allen--Cahn).
   - Restricts adaptive signed compressive collocation weighting exclusively to stochastic Wiener chaos modes ($\lvert \alpha \rvert \ge 1$) while keeping the deterministic mean mode ($\alpha = \mathbf{0}$) unweighted, paired with a scale-invariant second-moment energy regularizer (`src/training/burgers_energy_loss.py`).
2. **Hybrid Three-Way Dual-Weighted Residual (DWR) Certification & Enriched Cubic Closure (`src/diagnostics/dwr_wce.py`, `src/diagnostics/dwr_allencahn.py`, `src/diagnostics/dwr_burgers_2d.py`, `src/wce/enriched_cubic.py`):**
   - Decomposes target goal functional errors into neural residual optimization error (with a zero-extra-solve second-order PDE-Hessian monitor $\eta_{\mathrm{NN}}^{(2)}$), temporal chaos-shell truncation error ($K_t$), and polynomial chaos-order cutoff error ($P$), incorporating active-mode nonlinear back-reaction and closure-to-Galerkin feedback $\Delta\mathcal{N}_P^{\mathrm{act}}(\hat{u})$.
   - Implements intermediate cubic closure enrichment $\mathcal{C}_{P, Q}(u) = \Pi_{M, P}(u\,\Pi_{M, Q}(u^2))$ ($Q \in \{2, 3, 4\}$) and variational defect indicators $D_{P, Q}(\hat{u})$ at fixed output dimension $J$.
3. **Differentiable Risk-Averse Optimization Under Uncertainty (`experiments/run_s4_strengthening_gpu.py`, `experiments/run_s5_strengthening_gpu.py`, `experiments/run_s6_strengthening_gpu.py`):**
   - Amortizes parametric mean-plus-standard-deviation optimization ($\mathbb{E}[Q_1] + \beta_{\mathrm{risk}}\sqrt{\mathrm{Var}[Q_2] + \epsilon_{\mathrm{sd}}} + \Phi(a)$) via direct automatic differentiation through the frozen Wiener chaos operator with L-BFGS-B, certified by a $2\bar{\delta}$ suboptimality bound and a first-order quartic-variance risk DWR adjoint.

## Verified Experimental Summary (Kaggle Tesla T4 GPU)

| Benchmark | Configuration / Metric | Interior (`Int`) | Boundary-Stress (`Bnd`) | Repro Script |
|---|---|---|---|---|
| **1D Stochastic Burgers** (3 seeds, 3000 ep, $J=136$) | `uniform` baseline ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0236$, $0.3165$, $-0.0970$ | $0.0517$, $0.5250$, $-0.2044$ | [run_milestone4_strengthening_gpu.py](experiments/run_milestone4_strengthening_gpu.py) |
| **1D Stochastic Burgers** (3 seeds, 3000 ep, $J=136$) | `signed_comp` ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0233$, $0.2492$ ($-21.3\%$), $+0.0033$ | $0.0512$, $0.3840$ ($-26.9\%$), $-0.0709$ | [run_milestone4_strengthening_gpu.py](experiments/run_milestone4_strengthening_gpu.py) |
| **1D Stochastic Burgers** (3 seeds, 3000 ep, $J=136$) | `signed_comp_energy` ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0234$, $0.2502$ ($-20.9\%$), $+0.0017$ | $0.0514$, $0.3856$ ($-26.6\%$), $-0.0727$ | [run_milestone4_strengthening_gpu.py](experiments/run_milestone4_strengthening_gpu.py) |
| **1D Burgers vs. 4000-MC** (12 ICs, $N_x=64$) | Observable error reduction (`signed_comp_energy` vs. `uniform`) | $Q_{\mathrm{st}}$: $3.1\times$, $Q_T$: $2.9\times$, $Q_{\mathrm{loc}}$: $2.2\times$ | $Q_{\mathrm{st}}$: $2.3\times$, $Q_T$: $5.4\times$, $Q_{\mathrm{loc}}$: $1.6\times$ | [run_s5_strengthening_gpu.py](experiments/run_s5_strengthening_gpu.py) |
| **2D Periodic Burgers** (3 seeds, $24\times24\times21$, $J=10$) | `signed_comp` vs. `uniform` ($B_{\mathrm{norm}}$, $Q_{\mathrm{st}}$ / $Q_T$) | $+0.1130$ vs. $-0.1410$ (`+eng`: $+0.0803$, $Q_T$: $0.0369$) | $+0.0066$ vs. $-0.2389$ ($Q_{\mathrm{st}}$: $0.0342$ vs. $0.2389$, $7.0\times$) | [run_s6_strengthening_gpu.py](experiments/run_s6_strengthening_gpu.py) |
| **2D Burgers 3-Way DWR** (8 ICs, ref $(3,4,2)$, $J_{\mathrm{ref}}=91$) | Clean-shell $I_{\mathrm{fb}}$ & trained $(3,1)$ axis ID | $I_{\mathrm{fb}} \in [0.990, 1.078]$; `Kt` dom. $6/6$ | $I_{\mathrm{fb}} \in [1.136, 1.367]$ (vs. $I_{\mathrm{dir}} \le 6.817$); $11/12$ axis | [run_s7_strengthening_gpu.py](experiments/run_s7_strengthening_gpu.py) |
| **1D Burgers $T=2.0$ Stress Test** (3 seeds, 2000 ep, 4000-MC) | `signed_comp_energy` vs. `uniform` ($e_{\mathrm{var}}$, $Q_{\mathrm{st}}$, $Q_T$) | $Q_{\mathrm{loc}}$: $0.0215$ vs. $0.2380$ ($11.1\times$); MC $Q_{\mathrm{st}}$: $0.1388$ vs. $0.2338$ | $e_{\mathrm{var}}$: $-22.3\%$ ($0.3834$ vs. $0.4934$); MC $Q_T$: $2.0\times$ ($0.1628$ vs. $0.3232$) | [run_s7_strengthening_gpu.py](experiments/run_s7_strengthening_gpu.py) |
| **IC-Anchored Péclet Gate (S8)** (3 seeds, 1D $T=2.0$ & 2D $T=1.0$) | `ic_peclet_gated_comp_energy` vs. fixed-$c$ (`B_norm`, `e_var`, `Q_st`/`Q_T`) | 1D: $-0.0017$ vs. $+0.0551$, $0.1923$ vs. $0.2387$; 2D: $+0.0193$, $Q_{\mathrm{st}}$ $0.0233$ | 1D: $0.4241$ (vs. $0.4934$ uniform); 2D: $0.4195 \pm 0.0058$ (vs. $0.4184 \pm 0.0205$) | [run_s8_activity_gate_gpu.py](experiments/run_s8_activity_gate_gpu.py) |
| **Stochastic Allen--Cahn** (3 seeds, 1500 ep, $Q_{\mathrm{st}}$) | `Kt5_P1_J16` ($36.5\,\mathrm{s}$) vs. `Kt3_P2_J55` ($94.5\,\mathrm{s}$) | $0.0249 \pm 0.0009$ vs. $0.1353 \pm 0.0006$ | $0.0281 \pm 0.0007$ vs. $0.1228 \pm 0.0004$ | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |
| **2D Allen--Cahn Closure (S9)** ($24\times 24\times 21$, $J=55$, 3 seeds) | $\mathcal{C}_{2,3}$ vs. $\mathcal{C}_{2,2}$ (classical vs. $\mathcal{C}_{2,4}$; live gate) | $e_{\mathrm{var}}$: $50.4\times$, $Q_T$: $105\times$ ($2.27\times$ faster); gate $59.7\%$ | $e_{\mathrm{var}}$: $20.5\times$, $Q_T$: $131\times$ (MC $6.02\%$ vs. $8.36\%$); gate $59.7\%$ | [run_s9_allencahn_2d_gpu.py](experiments/run_s9_allencahn_2d_gpu.py) |
| **Full-Res 3-Way DWR** (12 ICs, $N_x=N_t=64$) | Burgers axis ID & Allen--Cahn effectivities | Burgers: $12/12$ exact axis; AC $I_{K_t} \in [0.983, 1.005]$ | AC $I_P \in [1.011, 1.143]$; per-IC $\mathrm{med}\,\lvert I_{\mathrm{NN}}^{(2)}\rvert \in [0.898, 1.128]$ | [run_s6_strengthening_gpu.py](experiments/run_s6_strengthening_gpu.py) |

### 60-Query Risk-Averse OUU Campaign (12 targets × 5 $\beta_{\mathrm{risk}}$, $N_{\mathrm{MC}}=4000$ validation)

- **Online & End-to-End Speedup:** Frozen $(5, 2)$ L-BFGS-B solves all 60 queries in $31.85\,\mathrm{s}$ online ($15.85\times$ speedup vs. executed autodiff Classical WCE at $504.73\,\mathrm{s}$). Including $241.6\,\mathrm{s}$ offline training gives $273.45\,\mathrm{s}$ end-to-end, achieving realized wall-clock break-even at **$30.65$ queries** (vs. $504.73\,\mathrm{s}$ AD-WCE).
- **Suboptimality & Certification:** Empirical $2\bar{\delta}$ bound holds on **$60/60$** queries (mean bound $0.00442$ vs. mean gap $0.00098$; $1$-solve holds on $58/60$), while the quartic-variance risk DWR adjoint reaches Pearson $r = 0.995$, $85.0\%$ sign agreement, and mean effectivity $1.055$.
- **Zero-Retraining OOD Generalization ($K_{\mathrm{IC}}=4, 5$ and Gaussian bumps):** Allen--Cahn $(5, 2)$ maintains $Q_{\mathrm{st}}$ errors of $0.67\%\text{--}1.64\%$, and Burgers `signed_comp_energy` beats `uniform` across all 6 OOD cells ($4.2\times\text{--}10.2\times$ interior $Q_{\mathrm{st}}$ gain; $\approx 3\times$ boundary-stress gain).

## Repository Structure

```text
.
├── configs/                 # Training and evaluation YAML configurations
├── experiments/             # CPU diagnostic audits (gap_audit/) and GPU suites (milestone1–4, s1, s4–s9)
├── scripts/                 # Paper figure & table generation and Kaggle utilities
├── src/
│   ├── diagnostics/         # Tangent amplification and 3-way DWR estimators (Burgers & Allen--Cahn)
│   ├── models/              # Transport-aligned 1D & 2D mass-conserving DeepONet / WCE models (incl. 2D Allen--Cahn)
│   ├── training/            # Mode-0-unweighted Burgers & adaptive Allen--Cahn losses
│   └── wce/                 # Wiener chaos multi-indices, Wick products, enriched closure
├── tests/                   # Unit tests for primitives, Malliavin/Wick ops, DWR, activity gate, and losses
├── LICENSE                  # MIT License
└── pyproject.toml           # Package configuration and pytest settings
```

Running the diagnostic or GPU scripts writes JSON summaries locally under `results/`.

## Quick Start & Reproduction

### 1. Environment & Unit Tests (CPU)

```bash
pip install -e ".[dev]"
pytest -v
```

### 2. CPU Diagnostics & Paper Asset Regeneration

```bash
python experiments/run_milestone1_diagnostics.py
python scripts/generate_paper_b_assets.py
```

### 3. Multi-Seed GPU Suites & Strengthening Audits

```bash
python -m experiments.run_milestone2_burgers_gpu --device cuda --output-dir results/milestone2
python -m experiments.run_milestone3_adaptive_ouu_gpu --device cuda --output-dir results/milestone3
python -m experiments.run_milestone4_strengthening_gpu --device cuda --output-dir results/milestone4
python -m experiments.run_s4_strengthening_gpu --device cuda --output-dir results/s4
python -m experiments.run_s5_strengthening_gpu --device cuda --output-dir results/s5
python -m experiments.run_s6_strengthening_gpu --device cuda --output-dir results/s6
python -m experiments.run_s7_strengthening_gpu --device cuda --out-dir results/s7_strengthening
python -m experiments.run_s8_activity_gate_gpu --scheme ic_peclet_gated_comp_energy --out-dir results/s8_ic_peclet
python -m experiments.run_s9_allencahn_2d_gpu --device cuda --out-dir results/s9_allencahn_2d
```

## License

This project is released under the [MIT License](LICENSE).
