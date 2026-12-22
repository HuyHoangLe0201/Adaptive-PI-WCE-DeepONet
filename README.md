# Energy-Calibrated and Goal-Oriented Adaptive Wiener Chaos Operators for Nonlinear Stochastic Partial Differential Equations

Reference implementation, reproducible diagnostics, multi-seed GPU benchmarks, and frozen experimental result logs for *Energy-Calibrated and Goal-Oriented Adaptive Wiener Chaos Operators for Nonlinear Stochastic Partial Differential Equations*.

## Methodological Highlights

1. **Dynamics-Aligned & Mass-Conserving Separable DeepONet (`src/models/transport_aligned_deeponet.py`, `src/models/burgers_2d_wce.py`, `src/diagnostics/tangent_amplification.py`):**
   - Evaluates periodic trunk features with trigonometric initial-condition lifting and enforces exact zeroth-order spatial mass conservation strictly for conservative 1D and 2D Burgers transport (disabled for non-conservative Allen--Cahn).
   - Restricts adaptive signed compressive collocation weighting exclusively to stochastic Wiener chaos modes ($\lvert \alpha \rvert \ge 1$) while keeping the deterministic mean mode ($\alpha = \mathbf{0}$) unweighted, paired with a scale-invariant second-moment energy regularizer (`src/training/burgers_energy_loss.py`).
2. **Hybrid Three-Way Dual-Weighted Residual (DWR) Certification & Enriched Cubic Closure (`src/diagnostics/dwr_wce.py`, `src/diagnostics/dwr_allencahn.py`, `src/diagnostics/dwr_burgers_2d.py`, `src/wce/enriched_cubic.py`):**
   - Decomposes target goal functional errors into neural residual optimization error (with a zero-extra-solve second-order PDE-Hessian monitor $\eta_{\mathrm{NN}}^{(2)}$), temporal chaos-shell truncation error ($K_t$), and polynomial chaos-order cutoff error ($P$), incorporating active-mode nonlinear back-reaction and closure-to-Galerkin feedback $\Delta\mathcal{N}_P^{\mathrm{act}}(\hat{u})$.
   - Implements intermediate cubic closure enrichment $\mathcal{C}_{P, q}(u) = \Pi_{M, P}(u\,\Pi_{M, q}(u^2))$ ($q \in \{2, 3, 4\}$) and variational defect indicators $D_{P, q}(\hat{u})$ at fixed output dimension $J$.
3. **Differentiable Risk-Averse Optimization Under Uncertainty (`experiments/run_s4_strengthening_gpu.py`, `experiments/run_s5_strengthening_gpu.py`, `experiments/run_s6_strengthening_gpu.py`):**
   - Amortizes parametric mean-plus-standard-deviation optimization ($\mathbb{E}[Q_1] + \beta_{\mathrm{risk}}\sqrt{\mathrm{Var}[Q_2] + \epsilon_{\mathrm{sd}}} + \Phi(a)$) via direct automatic differentiation through the frozen Wiener chaos operator with L-BFGS-B, certified by a $2\bar{\delta}$ suboptimality bound and a first-order quartic-variance risk DWR adjoint.

## Verified Experimental Summary (Kaggle Tesla T4 GPU)

| Benchmark | Configuration / Metric | Interior (`Int`) | Boundary-Stress (`Bnd`) | Repro Script |
|---|---|---|---|---|
| **1D Stochastic Burgers** (3 seeds, 3000 ep, $J=136$) | `uniform` baseline ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0236$, $0.3165$, $-0.0970$ | $0.0517$, $0.5250$, $-0.2044$ | [run_milestone4_strengthening_gpu.py](experiments/run_milestone4_strengthening_gpu.py) |
| **1D Stochastic Burgers** (3 seeds, 3000 ep, $J=136$) | `signed_comp` ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0233$, $0.2492$ ($-21.3\%$), $+0.0033$ | $0.0512$, $0.3840$ ($-26.9\%$), $-0.0709$ | [run_milestone4_strengthening_gpu.py](experiments/run_milestone4_strengthening_gpu.py) |
| **1D Stochastic Burgers** (3 seeds, 3000 ep, $J=136$) | `signed_comp_energy` ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0234$, $0.2502$ ($-20.9\%$), $+0.0017$ | $0.0514$, $0.3856$ ($-26.6\%$), $-0.0727$ | [run_milestone4_strengthening_gpu.py](experiments/run_milestone4_strengthening_gpu.py) |
| **1D Burgers vs. 4000-MC** (12 ICs, $N_x=64$) | Observable error reduction (`signed_comp_energy` vs. `uniform`) | $Q_{\mathrm{st}}$: $3.1\times$, $Q_T$: $2.9\times$, $Q_{\mathrm{loc}}$: $2.2\times$ | $Q_{\mathrm{st}}$: $2.3\times$, $Q_T$: $5.4\times$, $Q_{\mathrm{loc}}$: $1.6\times$ | [run_s5_strengthening_gpu.py](experiments/run_s5_strengthening_gpu.py) |
| **2D Periodic Burgers** (3 seeds, $24\times24\times21$, $J=10$) | `signed_comp` vs. `uniform` ($B_{\mathrm{st}}$, $Q_{\mathrm{st}}$ / $Q_T$) | $+0.1130$ vs. $-0.1410$ (`+eng`: $+0.0803$, $Q_T$: $0.0369$) | $+0.0066$ vs. $-0.2389$ ($Q_{\mathrm{st}}$: $0.0342$ vs. $0.2389$, $7.0\times$) | [run_s6_strengthening_gpu.py](experiments/run_s6_strengthening_gpu.py) |
| **1D Burgers $T=2.0$ Stress Test** (3 seeds, 2000 ep, 4000-MC) | `signed_comp_energy` vs. `uniform` ($e_{\mathrm{var}}$, $Q_{\mathrm{st}}$, $Q_T$) | $Q_{\mathrm{loc}}$: $0.0215$ vs. $0.2380$ ($11.1\times$); MC $Q_{\mathrm{st}}$: $0.1388$ vs. $0.2338$ | $e_{\mathrm{var}}$: $-22.3\%$ ($0.3834$ vs. $0.4934$); MC $Q_T$: $2.0\times$ ($0.1628$ vs. $0.3232$) | [run_s7_strengthening_gpu.py](experiments/run_s7_strengthening_gpu.py) |
| **IC-Anchored Péclet Gate (S8)** (3 seeds, 1D $T=2.0$ & 2D $T=1.0$) | `ic_peclet_gated_comp_energy` vs. fixed-$c$ (`B_norm`/`B_st`, `e_var`) | 1D: $-0.0017$ vs. $+0.0551$, $0.1923$; 2D: $B_{\mathrm{st}}=+0.0193$, $Q_{\mathrm{st}}$ $0.0233$ | 1D: $0.4241$ (vs. $0.4934$ uniform); 2D: $0.4195 \pm 0.0058$ (vs. $0.4184 \pm 0.0205$) | [run_s8_activity_gate_gpu.py](experiments/run_s8_activity_gate_gpu.py) |
| **1D Dirichlet Burgers FD — Interior-Shock (S11)** (3 seeds, $N_x=65$, zero FFTs) | `sat_ic_peclet_energy` vs. unclipped & `uniform` ($e_{\mathrm{var}}$, $Q_{\mathrm{loc}}$ / DWR) | $0.4221$ vs. $0.5616$ (`uncl.`) & $0.4140$ (`uni.`); $Q_{\mathrm{loc}}$: **$0.4144$** vs. $0.4240$ | $0.8997 \pm 0.0067$ vs. $0.9595$ (`uncl.`) & $0.8751$ (`uni.`); DWR $18/18$ in $[1.002, 1.181]$ | [run_s11_dirichlet_interior_shock_gpu.py](experiments/run_s11_dirichlet_interior_shock_gpu.py) |
| **1D Dirichlet Burgers FD — Wall-Impinging (S10/S10-A2)** (3 seeds, $N_x=65$, zero FFTs) | `sat_ic_peclet_energy` vs. unclipped & `uniform` ($e_{\mathrm{var}}$, $Q_{\mathrm{loc}}$ / DWR) | $0.3659$ vs. $0.6146$ (`uncl.`) & $0.3494$ (`uni.`); $Q_{\mathrm{loc}}$: **$0.3443$** vs. $0.3663$ | $0.7073 \pm 0.0016$ vs. $0.8517$ (`uncl.`) & $0.6565$ (`uni.`); DWR $18/18$ in $[0.976, 1.169]$ | [run_s10_strengthening_gpu.py](experiments/run_s10_strengthening_gpu.py) |
| **Periodic $P=2\to 3$ DWR (S10)** ($K_x=2, K_t=3, J=28\to 84$, 4 ICs) | Active back-reaction $I_{\mathrm{fb}}$ vs. direct $I_{\mathrm{dir}}$ | $Q_{\mathrm{st}}$: $0.893$ vs. $34.47$; $Q_{\mathrm{loc}}$: $1.019$ vs. $-0.800$ | $Q_{\mathrm{st}}$: $1.369$ vs. $-27.93$; $Q_{\mathrm{loc}}$: $1.514$ vs. $-1.571$ | [run_s10_strengthening_gpu.py](experiments/run_s10_strengthening_gpu.py) |
| **Stochastic Allen--Cahn** (3 seeds, 1500 ep, $Q_{\mathrm{st}}$) | `Kt5_P1_J16` ($36.5\,\mathrm{s}$) vs. `Kt3_P2_J55` ($94.5\,\mathrm{s}$) | $0.0249 \pm 0.0009$ vs. $0.1353 \pm 0.0006$ | $0.0281 \pm 0.0007$ vs. $0.1228 \pm 0.0004$ | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |
| **2D Allen--Cahn Closure (S9)** ($24\times 24\times 21$, $J=55$, 3 seeds) | $\mathcal{C}_{2,3}$ vs. $\mathcal{C}_{2,2}$ (classical vs. $\mathcal{C}_{2,4}$; live gate) | $e_{\mathrm{var}}$: $50.4\times$, $Q_T$: $105\times$ ($2.27\times$ faster); gate $59.7\%$ | $e_{\mathrm{var}}$: $20.5\times$, $Q_T$: $131\times$ (MC $6.02\%$ vs. $8.36\%$); gate $59.7\%$ | [run_s9_allencahn_2d_gpu.py](experiments/run_s9_allencahn_2d_gpu.py) |
| **1D Cubic-Flux Burgers (S12)** (3 seeds, 3000 ep, $J=55$) | `prop1_sat_energy` / `unsigned_flux_sat` vs. `naive_slope_sat` & `unclipped` | `e_var`: $0.292$ / **$0.277$** vs. $0.315$ & $0.354$; DWR $I_{\mathrm{NN}}^{(2)} \in [0.981, 1.006]$ | `e_var`: $0.590$ / **$0.578$** vs. $0.612$ & $0.618$; $\mathcal{C}_{2,3}$ $3.0\times$ vs. $\mathcal{C}_{2,2}$ (ref. $\mathcal{C}_{2,4}$) | [run_s12_cubic_flux_gpu.py](experiments/run_s12_cubic_flux_gpu.py) |
| **3-Seed Allen--Cahn DWR (S13-A)** (3 seeds, $N_x=N_t=64$, 12 ICs) | `Kt5_P1` / `Kt5_P2` ($I_{K_t}$, $I_P$, $I_{\mathrm{tot}}$) | $I_{K_t}$: $0.984$ / $1.001$; $I_P$: $1.037 / 1.051 / 1.014$ | $I_{K_t}$: $0.963$ / $1.012$; $I_P$: $1.092 / 1.133 / 1.025$ | [run_s13_multiseed_ouu_dwr_gpu.py](experiments/run_s13_multiseed_ouu_dwr_gpu.py) |
| **1D Burgers Stateful RBA/RAD & PI-WCE-FNO (S15)** (3 seeds, mode-0 unw.) | `rba_stateful` / `rad_resample`; `FNO` signed vs. uniform | $0.3106$ / $0.3114$; FNO $Q_{\mathrm{loc}}$ $-33.2\%$ | $0.5075$ / $0.5206$; FNO $e_{\mathrm{var}}$ $0.6201$ vs. $0.6338$ | [run_s15_rba_fno_burgers_gpu.py](experiments/run_s15_rba_fno_burgers_gpu.py) |
| **1D Cubic-Flux De-Confounded (S14)** (3 seeds, 3000 ep, $J=55$) | `prop1_sat` vs. `unsigned_flux_sat`; gated+Eng pair | $0.2905$ vs. **$0.2769$**; $0.292$ vs. $0.2800$ | $0.5954$ vs. **$0.5778$**; $0.590$ vs. $0.5808$ | [run_s14_cubic_deconfound_gpu.py](experiments/run_s14_cubic_deconfound_gpu.py) |
| **3-Seed DWR & Live Alg 1 (S16)** (3 seeds, 12 ICs, $N_x=N_t=64$) | Burgers Panel B DWR; AC $(3,2)$ DWR; live FT loop | Burgers Int $Q_T$ $I_{\mathrm{NN}}^{(2)}=0.988$ (vs. $-4.65$); AC $I_{K_t}=1.006$ | Live Alg 1: 2 FT rounds ($84.0\,\mathrm{s}$), $I_{\mathrm{tot}}=1.081$ | [run_s16_multiseed_dwr_alg1_gpu.py](experiments/run_s16_multiseed_dwr_alg1_gpu.py) |
| **Two-Regime Closure Crossover (S17-A/C)** (3 seeds) | 2D AC latched Step-4 vs. 1D smooth float64 crossover | 2D: $293.6\,\mathrm{s}$ ($+11.8\%$ vs. $+27.6\%$ flip-flop) | 1D: latched $\mathcal{C}_{2,3}$ beats $\mathcal{C}_{2,2}$ $3/3$ ($Q_T$ $-40.6\%$) | [run_s17c_neural_crossover_cpu.py](experiments/run_s17c_neural_crossover_cpu.py) |
| **Unified OUU Fairness (S18)** (3 seeds, $d_a=3, 6$ vs. sup. $N=32/64$) | Label-free PI-WCE $(5,2)$ vs. supervised WCE-DeepONet | $d_a=3$: $242.8\,\mathrm{s}$ vs. $52.8\,\mathrm{s}$ (BE $35.0$ / $45.1$ q) | $d_a=6$: max gap $0.0126$ vs. $0.0217$ ($1.7\times$ lower) | [run_s18_ouu_fairness_gpu.py](experiments/run_s18_ouu_fairness_gpu.py) |
| **Full-Res 3-Way DWR** (12 ICs, $N_x=N_t=64$) | Burgers axis ID & Allen--Cahn effectivities | AC $I_{K_t}$ ($Q_{\mathrm{st}}$): $0.963\text{--}1.025$ | AC $I_P \in [1.014, 1.133]$; $\mathrm{med}\,\lvert I_{\mathrm{NN}}^{(2)}\rvert \in [0.881, 1.202]$ | [run_s6_strengthening_gpu.py](experiments/run_s6_strengthening_gpu.py) |

### 60-Query Risk-Averse OUU Campaign (12 targets × 5 $\beta_{\mathrm{risk}}$, $N_{\mathrm{MC}}=4000$ validation)

- **Online & End-to-End Speedup:** Frozen $(5, 2)$ L-BFGS-B solves all 60 queries in $31.85\,\mathrm{s}$ online ($15.85\times$ speedup vs. executed autodiff Classical WCE at $504.73\,\mathrm{s}$). Including $241.6\,\mathrm{s}$ offline training gives $273.45\,\mathrm{s}$ end-to-end, achieving realized wall-clock break-even at **$30.65$ queries** (vs. $504.73\,\mathrm{s}$ AD-WCE).
- **Suboptimality & Certification (seed 42):** Empirical two-point $2\bar{\delta}_{2\mathrm{pt}}$ bound holds on **$60/60$** queries (mean bound $0.00442$ vs. mean gap $0.00098$; tighter middle bound holds on $58/60$ at $\varepsilon_{\mathrm{opt}}=0$ and $60/60$ including $\varepsilon_{\mathrm{opt}}$; single-solve local heuristic $2|\mathcal{R}_{\mathrm{ref}}(a_{\mathrm{surr}}^*) - \mathcal{R}_{\mathrm{surr}}(a_{\mathrm{surr}}^*)|$ holds on $42/60$), while the quartic-variance risk DWR adjoint reaches Pearson $r = 0.995$, $85.0\%$ sign agreement, median effectivity $1.224$ (mean $1.055$).
- **6D Risk-Averse OUU Stress Test (S10-C, seed 42, zero retraining, 20 queries):** Fixed $c_0 = 0.90$ across all 6 Fourier coefficients $(a_1, b_1, a_2, b_2, a_3, b_3)$ yields $0.89\%$ mean risk error, $16.15\times$ online speedup vs. AD-WCE ($0.81\,\mathrm{s}$ vs. $13.05\,\mathrm{s}$), $49.89\times$ vs. FD-WCE ($40.31\,\mathrm{s}$), logged break-even at $21.3$ queries (AD) and $6.6$ queries (FD; $19.7 / 6.1$ using $241.6\,\mathrm{s}$ training), quartic DWR Pearson $r = 0.9994$ ($95.0\%$ sign agreement, mean effectivity $1.110$), and $17/20$ single-solve local heuristic satisfaction.
- **3-Seed OUU Replication (S13-B & S13-C):** At $d_a=3$ (60 queries, 3 seeds), $(5, 2)$ achieves $0.52\% \pm 0.05\%$ mean risk error, $18.28 \pm 0.89\times$ online speedup vs. AD-WCE ($449.96\,\mathrm{s}$), break-even at $33.1 \pm 0.1$ queries, $99.4\%$ two-point bound coverage, and quartic DWR Pearson $r = 0.9956 \pm 0.0031$. At $d_a=6$ (20 queries, 3 seeds, zero retraining), $(5, 2)$ maintains $0.76\% \pm 0.15\%$ risk error, $16.13 \pm 2.22\times$ online speedup vs. AD-WCE ($9.43\,\mathrm{s}$/q) and $49.52 \pm 6.81\times$ vs. FD-WCE ($28.96\,\mathrm{s}$/q), break-even at $26.5$ (AD) and $8.3$ (FD) queries, $100\%$ two-point bound coverage, and quartic DWR $r = 0.9993 \pm 0.0003$ ($100\%$ sign agreement).
- **Zero-Retraining OOD Generalization ($K_{\mathrm{IC}}=4, 5$ and Gaussian bumps):** Allen--Cahn $(5, 2)$ maintains $Q_{\mathrm{st}}$ errors of $0.67\%\text{--}1.64\%$, and Burgers `signed_comp_energy` beats `uniform` across all 6 OOD cells ($4.2\times\text{--}10.2\times$ interior $Q_{\mathrm{st}}$ gain; $\approx 3\times$ boundary-stress gain).

## Repository Structure

```text
.
├── configs/                 # Training and evaluation YAML configurations
├── experiments/             # CPU diagnostic audits (gap_audit/), GPU suites (milestone1–4, s1, s4–s18), Fig. 7 script
├── results/frozen/          # Canonical frozen JSON summaries and diagnostic NPZ fields (incl. S12–S18)
├── scripts/                 # Paper figure & table generation and Kaggle utilities
├── src/
│   ├── diagnostics/         # Tangent amplification and 3-way DWR estimators (Burgers & Allen--Cahn)
│   ├── models/              # 1D/2D periodic & 1D Dirichlet FD WCE / DeepONet models (Burgers & 2D Allen--Cahn)
│   ├── training/            # Mode-0-unweighted Burgers & adaptive Allen--Cahn losses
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

### 2. CPU Diagnostics & Paper Asset Regeneration

```bash
python experiments/run_milestone1_diagnostics.py
python scripts/generate_method_schematic.py
python scripts/generate_paper_b_assets.py
python scripts/generate_fig6_activity_gate.py
python experiments/plot_fig7_physical_fields.py
```

### 3. Multi-Seed GPU Suites & Strengthening Audits

```bash
python -m experiments.run_milestone2_burgers_gpu --device cuda --output-dir results/milestone2
python -m experiments.run_milestone3_adaptive_ouu_gpu --device cuda --output-dir results/milestone3
python -m experiments.run_milestone4_strengthening_gpu --device cuda --output-dir results/milestone4
python -m experiments.run_s4_strengthening_gpu --device cuda --ckpt-dir results/milestone4 --output-dir results/s4
python -m experiments.run_s5_strengthening_gpu --device cuda --ckpt-dir results/milestone4 --output-dir results/s5
python -m experiments.run_s6_strengthening_gpu --ckpt-dir results/milestone4 --out-dir results/s6_strengthening
python -m experiments.run_s7_strengthening_gpu --out-dir results/s7_strengthening
python -m experiments.run_s8_activity_gate_gpu --scheme ic_peclet_gated_comp_energy --out-dir results/s8_ic_peclet
python -m experiments.run_s9_allencahn_2d_gpu --device cuda --out-dir results/s9_allencahn_2d
python -m experiments.run_s10_strengthening_gpu --ckpt-dir results/milestone4 --out-dir results/s10_strengthening
python -m experiments.run_s10a2_dirichlet_saturated_gpu --out-dir results/s10a2_dirichlet_sat
python -m experiments.run_s11_dirichlet_interior_shock_gpu --out-dir results/s11_dirichlet_interior_shock
python -m experiments.run_s11_dirichlet_clean_shell_dwr  # zeroed active residual, signed (3,1)->(5,2) audit
python -m experiments.run_s12_cubic_flux_gpu --out-dir results/s12_cubic_flux
python -m experiments.run_s13_multiseed_ouu_dwr_gpu --out-dir results/s13_multiseed_ouu_dwr
python experiments/plot_fig7_physical_fields.py --npz results/frozen/fields_2d_fig7.npz --pdf-out paper/figures/fig7_physical_fields_2d.pdf
```

## License

This project is released under the [MIT License](LICENSE).
