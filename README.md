# Energy-Calibrated and Goal-Oriented Adaptive Wiener Chaos Operators for Nonlinear Stochastic Partial Differential Equations

Reference implementation, reproducible diagnostics, multi-seed GPU benchmarks, and frozen experimental result logs for *Energy-Calibrated and Goal-Oriented Adaptive Wiener Chaos Operators for Nonlinear Stochastic Partial Differential Equations*.

## Methodological Highlights

1. **Dynamics-Aligned & Mass-Conserving Separable DeepONet (`src/models/transport_aligned_deeponet.py`, `src/models/burgers_2d_wce.py`, `src/diagnostics/tangent_amplification.py`):**
   - Evaluates periodic trunk features with trigonometric initial-condition lifting and enforces exact zeroth-order spatial mass conservation strictly for conservative 1D and 2D Burgers transport (disabled for non-conservative Allen--Cahn).
   - Restricts adaptive signed compressive collocation weighting exclusively to stochastic Wiener chaos modes ($\lvert \alpha \rvert \ge 1$) while keeping the deterministic mean mode ($\alpha = \mathbf{0}$) unweighted, combined with a scale-invariant second-moment energy regularizer (`src/training/burgers_energy_loss.py`).
2. **Hybrid Three-Way Dual-Weighted Residual (DWR) Certification & Enriched Cubic Closure (`src/diagnostics/dwr_wce.py`, `src/diagnostics/dwr_allencahn.py`, `src/diagnostics/dwr_burgers_2d.py`, `src/wce/enriched_cubic.py`):**
   - Decomposes target goal functional errors into neural residual optimization error (with a zero-extra-solve second-order PDE-Hessian monitor $\eta_{\mathrm{NN}}^{(2)}$), temporal chaos-shell truncation error ($K_t$), and polynomial chaos-order cutoff error ($P$), incorporating active-mode nonlinear back-reaction and closure-to-Galerkin feedback $\Delta\mathcal{N}_P^{\mathrm{act}}(\hat{u})$.
   - Implements intermediate cubic closure enrichment $\mathcal{C}_{P, \tilde{P}}(u) = \Pi_{M, P}(u\,\Pi_{M, \tilde{P}}(u^2))$ ($\tilde{P} \in \{2, 3, 4\}$) and variational quartic Ginzburg--Landau defect indicators $D_{P, \tilde{P}}(\hat{u})$ at fixed output dimension $J$.
3. **Differentiable Risk-Averse Optimization Under Uncertainty (`experiments/run_s23_ouu_certified_v3_gpu.py`):**
   - Amortizes parametric mean-plus-standard-deviation optimization ($\mathbb{E}[Q_1] + \beta_{\mathrm{risk}}\sqrt{\mathrm{Var}[Q_2] + \epsilon_{\mathrm{sd}}} + \Phi(a)$) via direct automatic differentiation through the frozen Wiener chaos operator with L-BFGS-B, certified by a $2\bar{\delta}$ suboptimality bound, a first-order quartic-variance risk DWR adjoint, and post-hoc box-constrained quadratic lower bounds (`Cert-Adj` / `Cert-Sur`).

## Verified Experimental Summary (Kaggle Tesla T4 GPU)

| Benchmark | Configuration / Metric | Interior (`Int`) | Boundary-Stress (`Bnd`) | Repro Script |
|---|---|---|---|---|
| **1D Stochastic Burgers, Panel B** (3 seeds, 2000 ep, $J=136$) | `uniform` / visit-matched `RBA` / `signed_comp` ($e_{\mathrm{var}}$) | $0.3600$ / $0.3370$ / **$0.2839$** | $0.5558$ / $0.5344$ / **$0.4317$** | [run_s20_burgers_unified_fno_gpu.py](experiments/run_s20_burgers_unified_fno_gpu.py), [run_s25_burgers_rba_fno_v3_gpu.py](experiments/run_s25_burgers_rba_fno_v3_gpu.py) |
| **1D Burgers RBA Control** (3 seeds, matched session, 2048-IC) | `signed_comp` vs. visit-matched `RBA` ($5.00\times$ contrast) | $e_{\mathrm{var}}$: $-15.5\%$ ($0.2849$ vs. $0.3370$) | $e_{\mathrm{var}}$: $-19.0\%$ ($0.4332$ vs. $0.5344$) | [run_s25_burgers_rba_fno_v3_gpu.py](experiments/run_s25_burgers_rba_fno_v3_gpu.py) |
| **Decoupled 1.99M PI-WCE FNO** (3 seeds, 2000 ep, sat.\ Eq.\ (13)) | `signed_comp` vs. `uniform` ($e_{\mathrm{var}}$, $Q_{\mathrm{loc}}$) | $0.1456 \to$ **$0.1233$** ($-15.3\%$); $Q_{\mathrm{loc}}$: **$-41.4\%$** | $0.3587 \to$ **$0.3169$** ($-11.6\%$); $Q_{\mathrm{loc}}$: **$-12.5\%$** | [run_s25_burgers_rba_fno_v3_gpu.py](experiments/run_s25_burgers_rba_fno_v3_gpu.py) |
| **1D Burgers vs. 4000-MC** (3 seeds, 12 ICs, $N_x=64$) | `signed_comp_energy` vs. `uniform` ($e_{\mathrm{var}}$, $Q_T$) | $0.2634$ vs. $0.3907$; $Q_T$: **$4.5\times$** ($0.0374$ vs. $0.1687$) | $0.4077$ vs. $0.5544$; $Q_T$: **$2.3\times$** ($0.1221$ vs. $0.2829$) | [run_s16_multiseed_dwr_alg1_gpu.py](experiments/run_s16_multiseed_dwr_alg1_gpu.py) |
| **2D Periodic Burgers, $P=1$** (3 seeds, $24\times24\times21$, $J=10$) | `signed_comp` vs. `uniform` ($B_{\mathrm{st}}$, $Q_{\mathrm{st}}$) | $+0.1130$ vs. $-0.1410$ | $+0.0066$ vs. $-0.2389$ ($Q_{\mathrm{st}}$: **$7.0\times$**) | [run_s6_strengthening_gpu.py](experiments/run_s6_strengthening_gpu.py), [run_s8_activity_gate_gpu.py](experiments/run_s8_activity_gate_gpu.py) |
| **2D Periodic Burgers, $P=2$** (3 seeds, $24\times24\times21$, $J=15$, 2000-MC) | `signed_comp_energy` vs. `uniform` ($Q_{\mathrm{st}}$ / $Q_{\mathrm{loc}}$, MC $e_{\mathrm{var}}$) | $Q_{\mathrm{loc}}$: **$3.1\times$**; MC $e_{\mathrm{var}}$: **$-25.7\%$** ($0.3670$ vs. $0.4939$) | $Q_{\mathrm{st}}$: **$5.7\times$** ($0.0508$ vs. $0.2919$); MC $e_{\mathrm{var}}$: **$-15.3\%$** | [run_s22_2d_p2_regime_map_gpu.py](experiments/run_s22_2d_p2_regime_map_gpu.py) |
| **1D Burgers $T=2.0$ & IC-Pe Gate** (3 seeds, 2000 ep, 4000-MC) | Fixed-$c$ / IC-Pe gate vs. `uniform` ($B_{\mathrm{norm}}$, $e_{\mathrm{var}}$) | IC-Pe: $-0.0017$ (vs. $+0.0551$), $e_{\mathrm{var}}$ **$0.1923$** | Fixed-$c$: **$0.3834$** ($-22.3\%$); IC-Pe: $0.4241$ (vs. $0.4934$) | [run_s7_strengthening_gpu.py](experiments/run_s7_strengthening_gpu.py), [run_s8_activity_gate_gpu.py](experiments/run_s8_activity_gate_gpu.py) |
| **1D Dirichlet Burgers FD** (3 seeds, $N_x=65$, zero FFTs) | Saturated `IC-Pe+Eng` vs. unclipped & `uniform` ($Q_{\mathrm{loc}}$) | Int-shock: **$0.4144$** vs. $0.4240$; wall: **$0.3443$** vs. $0.3663$ | DWR $36/36$ in $[0.976, 1.181]$; clean-shell $7/12$ in $[0.984, 1.030]$ | [run_s10a2_dirichlet_saturated_gpu.py](experiments/run_s10a2_dirichlet_saturated_gpu.py), [run_s11_dirichlet_interior_shock_gpu.py](experiments/run_s11_dirichlet_interior_shock_gpu.py) |
| **1D Cubic-Flux Burgers** (3 seeds, 3000 ep, $J=55$) | `prop1_sat` / `unsigned_flux_sat` vs. `naive_slope_sat` | $0.291$ / **$0.277$** vs. $0.315$; unclipped $0.354$ | $0.595$ / **$0.578$** vs. $0.612$; DWR $I_{\mathrm{NN}}^{(2)} \in [0.979, 1.110]$ | [run_s12_cubic_flux_gpu.py](experiments/run_s12_cubic_flux_gpu.py), [run_s14_cubic_deconfound_gpu.py](experiments/run_s14_cubic_deconfound_gpu.py) |
| **Stochastic Allen--Cahn** (3 seeds, 1500 ep, $N_x=N_t=64$) | `Kt5_P1_J16` ($36.5\,\mathrm{s}$) vs. `Kt3_P2_J55` ($94.5\,\mathrm{s}$) | $Q_{\mathrm{st}}$: **$0.0249$** vs. $0.1353$; $I_{K_t} \in [0.984, 1.006]$ | $Q_{\mathrm{st}}$: **$0.0281$** vs. $0.1228$; $I_P \in [1.025, 1.133]$ | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py), [run_s13_multiseed_ouu_dwr_gpu.py](experiments/run_s13_multiseed_ouu_dwr_gpu.py) |
| **Full-Lattice Live Algorithm 1** (3 seeds, $\{(3,1)\dots(7,2)\}$) | Certified convergence with **$0$** fine-tuning rounds | $Q_T$ ($\tau=8\times 10^{-4}$): $(3,1)\to(3,2)$ in $131.7\,\mathrm{s}$ (**$4.62\times$**) | $Q_{\mathrm{st}}$ ($\tau=1.5\times 10^{-3}$): $328.6\,\mathrm{s}$ (**$1.85\times$**); $8\times 10^{-4}$: $939.1\,\mathrm{s}$ | [run_s24_alg1_closure_v3_gpu.py](experiments/run_s24_alg1_closure_v3_gpu.py) |
| **2D Allen--Cahn Closure** (3 seeds, $24\times24\times21$, $J=55$) | $\mathcal{C}_{2,3}$ vs. $\mathcal{C}_{2,2}$ (classical; defect-latched) | Classical: $e_{\mathrm{var}}$ $50.4\times$, $Q_T$ $105\times$ ($2.27\times$ faster) | Classical: MC $6.02\%$ vs. $8.36\%$; latched $+11.8\%$ vs. $+27.6\%$ flip-flop | [run_s9_allencahn_2d_gpu.py](experiments/run_s9_allencahn_2d_gpu.py), [run_s17_closure_neural_gpu.py](experiments/run_s17_closure_neural_gpu.py) |
| **1D Closure Crossover** (3 seeds, float64) | Defect-latched PINN & authentic Step-4 24-IC operator | PINN: $Q_T$ **$-40.7\%$** vs. $\mathcal{C}_{2,4}$ | 24-IC op: **$64.9\times$** gate sep., $98.7\%$ shift rec., MC **$-31.6\%$** ($1.32\times$ faster) | [run_s17c_neural_crossover_cpu.py](experiments/run_s17c_neural_crossover_cpu.py), [run_s24b2_closure_operator_v3_gpu.py](experiments/run_s24b2_closure_operator_v3_gpu.py) |

### Unified 3-Seed Risk-Averse OUU Campaign (`S23`: $d_a = 3, 6$, and Batched Joint $8$D)

- **Online Speedups & Break-Even (`PI-WCE (5, 2)` vs. hand-coded `Adj-WCE`):** Online solves achieve **$12.75\times$** ($d_a = 3$, $24.31$ vs. $308.33\,\mathrm{s}$), **$12.34\times$** ($d_a = 6$, $11.24$ vs. $138.07\,\mathrm{s}$), and **$13.72\times$** (joint $8$D, $12.97$ vs. $177.84\,\mathrm{s}$). Single-stage break-even occurs at **$49.0$**, **$36.6$**, and **$33.8$** queries (or **$63.4$**, **$47.3$**, and **$43.7$** queries including full $300.1\,\mathrm{s}$ Algorithm 1 exploration). Hand-coded `Adj-WCE` outperforms unrolled `AD-WCE` by $1.25\text{--}1.56\times$, and vectorized Sobol `Fair Sup. WCE` dominates offline cost when a fast classical solver exists ($3.7\,\mathrm{s}$ for $N=64$ to $29.9\,\mathrm{s}$ for $N=512$).
- **Accuracy, Coverage & Post-Hoc Hessian Certification:** Full-risk errors against $4000$-sample It\^o MC are **$1.46\%$** ($d_a=3$), **$0.80\%$** ($d_a=6$), and **$0.85\%$** (joint $8$D), matching classical $(7, 2)$ ($0.79\%\text{--}1.33\%$), with **$98.9\%\text{--}100\%$** two-point coverage. Post-hoc `Cert-Adj` ($\mu_{\mathrm{loc}} = 0.8\,\lambda_{\min}$; $186.2\,\mathrm{s}, 124.5\,\mathrm{s}, 149.1\,\mathrm{s}$ for $d_a+1$ adjoint solves/query, separate from online optimization) achieves **$100.0\%$** coverage on all locally strongly convex queries ($58.3\%\text{--}80.0\%$, median tightness $1.56\text{--}1.83\times$) and flags $18.3\%\text{--}41.7\%$ indefinite queries. Single-gradient `Cert-Sur` (zero extra PDE solves for its autograd Hessian) achieves $82.8\%\text{--}95.3\%$ coverage ($2.21\text{--}2.98\times$ tightness).
- **3-Seed Zero-Retraining OOD Generalization ($K_{\mathrm{IC}}=4, 5$ and Gaussian bumps):** Burgers `signed_comp_energy` lowers Int $Q_{\mathrm{st}}$ error by **$2.3\text{--}5.8\times$** and Bnd $Q_{\mathrm{st}}$ by **$1.7\text{--}2.2\times$** across all six cells. Allen--Cahn $(5, 2)$ retains $Q_{\mathrm{st}}$ errors of **$0.83\%\text{--}1.85\%$** (Int) and **$1.32\%\text{--}2.25\%$** (Bnd).

## Repository Structure

```text
.
├── configs/                 # Training and evaluation YAML configurations
├── experiments/             # CPU diagnostic audits (gap_audit/), GPU suites (milestone1–4, s1, s4–s25), Fig. 7 script
├── results/frozen/          # Canonical frozen JSON summaries and diagnostic NPZ fields (incl. S12–S25)
├── scripts/                 # Standalone TikZ/PGFPlots figure generator (generate_jcp_tikz_figures.py) & Kaggle tools
├── src/
│   ├── diagnostics/         # Tangent amplification and 3-way DWR estimators (Burgers & Allen--Cahn)
│   ├── models/              # 1D/2D periodic & 1D Dirichlet FD WCE / DeepONet / FNO models
│   ├── training/            # Mode-0-unweighted Burgers, cubic-flux & adaptive Allen--Cahn losses
│   └── wce/                 # Wiener chaos multi-indices, Wick products, enriched closure
├── tests/                   # Unit tests for primitives, Malliavin/Wick ops, DWR, activity gate, and losses
├── LICENSE                  # MIT License
└── pyproject.toml           # Package configuration and pytest settings
```

Tracked canonical JSON summaries and 2D diagnostic fields live under `results/frozen/`. Running the diagnostic or GPU scripts writes new outputs locally under `results/`.

## Quick Start & Reproduction

### 1. Environment & Unit Tests (CPU)

```bash
pip install -e ".[dev]"
pytest -v
```

### 2. CPU Diagnostics & Standalone Figure Generation

```bash
python experiments/run_milestone1_diagnostics.py
python scripts/generate_jcp_tikz_figures.py
python experiments/plot_fig7_physical_fields.py --npz results/frozen/fields_2d_fig7.npz --pdf-out paper/figures/fig7_physical_fields_2d.pdf
```

### 3. Multi-Seed GPU Suites & Strengthening Audits (`S4`–`S25`)

```bash
python -m experiments.run_milestone2_burgers_gpu --device cuda --output-dir results/milestone2
python -m experiments.run_milestone3_adaptive_ouu_gpu --device cuda --output-dir results/milestone3
python -m experiments.run_milestone4_strengthening_gpu --device cuda --output-dir results/milestone4
python -m experiments.run_s10a2_dirichlet_saturated_gpu --out-dir results/s10a2_dirichlet_sat
python -m experiments.run_s11_dirichlet_interior_shock_gpu --out-dir results/s11_dirichlet_interior_shock
python -m experiments.run_s12_cubic_flux_gpu --out-dir results/s12_cubic_flux
python -m experiments.run_s13_multiseed_ouu_dwr_gpu --out-dir results/s13_multiseed_ouu_dwr
python -m experiments.run_s14_cubic_deconfound_gpu --out-dir results/s14_cubic_deconfound
python -m experiments.run_s16_multiseed_dwr_alg1_gpu --out-dir results/s16_multiseed_dwr_alg1
python -m experiments.run_s17_closure_neural_gpu --out-dir results/s17_closure_neural
python -m experiments.run_s17c_neural_crossover_cpu --out-dir results/s17c_neural_crossover
python -m experiments.run_s20_burgers_unified_fno_gpu --out-dir results/s20_burgers_unified_fno
python -m experiments.run_s22_2d_p2_regime_map_gpu --out-dir results/s22_2d_p2_regime_map
python -m experiments.run_s23_ouu_certified_v3_gpu --out-dir results/s23_ouu_certified_v3
python -m experiments.run_s24_alg1_closure_v3_gpu --out-dir results/s24_alg1_closure_v3
python -m experiments.run_s24b2_closure_operator_v3_gpu --out-dir results/s24b2_closure_operator_v3
python -m experiments.run_s25_burgers_rba_fno_v3_gpu --out-dir results/s25_burgers_rba_fno_v3
```

## License

This project is released under the [MIT License](LICENSE).
